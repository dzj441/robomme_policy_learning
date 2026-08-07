import dataclasses
import json
import os
import shutil
import time
from pathlib import Path
from typing import Optional, Any, Tuple

import numpy as np

from openpi_client import websocket_client_policy as _websocket_client_policy
from openpi_client.stateless_mme_client_policy import StatelessMMEWebsocketClientPolicy
from utils import (
    pack_buffer,
    check_args,
    TASK_NAME_LIST,
    TASK_WITH_VIDEO_DEMO,
    SUBGOAL_TYPES,
    EpisodeState,
    EpisodeTraceRecorder,
)
from utils import RolloutRecorder
from env_runner import EnvRunner
from subgoal_predictor import build_subgoal_predictor, SubgoalPredictorBase

# qwen3-vl environment variables
os.environ['IMAGE_MAX_TOKEN_NUM'] = '256'
os.environ['VIDEO_MAX_TOKEN_NUM'] = '64'
os.environ['FPS_MAX_FRAMES'] = '10'



@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8011

    obs_horizon: int = 16
    max_steps: int = 1300
    num_episodes: int = 50
    save_dir: str = "runs/evaluation"
    overwrite: bool = False

    use_history: bool = True
    policy_name: str = "dummy_test"
    model_seed: int = 42
    model_ckpt_id: int = 80000
    serving_mode: str = "legacy"
    video_mode: str = "save"
    lazy_history_encode: bool = False
    history_transport_dtype: str = "float32"
    work_queue_dir: str = ""
    worker_id: int = -1
    episode_ids: str = ""
    trace_dir: str = ""
    trace_label: str = ""

    # task control
    re_eval_tasks: str = "" # tasks split by comma
    only_tasks: str = "" # tasks split by comma
    exclude_tasks: str = "" # tasks split by comma

    # VLM subgoal predictor
    use_oracle: bool = False
    use_qwenvl: bool = False
    use_memer: bool = False
    use_gemini: bool = False
    subgoal_type: Optional[str] = None  # [simple_subgoal, grounded_subgoal]
    gemini_model_name: str = "gemini-2.5-pro"
    qwenvl_simpleSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/simple_subgoal/checkpoint-1400"
    qwenvl_groundSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200"
    memer_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
    subgoal_keep_period: int = 1 # ever subgoal should be kept for this many steps
    # this can accelerate the evaluation process for symbolic memory
    # In our experiments, we just set this to 1



class EpisodeEvaluator:
    def __init__(self, args: Args, save_dir: Path):
        self.args = args
        self.save_dir = save_dir

    def eval_each_episode(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        video_save_dir: Path,
    ) -> str:
        trace = None
        if self.args.trace_dir:
            trace = EpisodeTraceRecorder(
                self.args.trace_dir,
                env_runner.env_id,
                int(env_runner.episode_id),
                worker_id=self.args.worker_id,
                label=self.args.trace_label,
            )
            episode_seed, difficulty_hint = env_runner.env_builder.resolve_episode(
                int(env_runner.episode_id)
            )
            trace.record(
                "episode_begin",
                task=env_runner.env_id,
                episode_id=int(env_runner.episode_id),
                episode_seed=episode_seed,
                difficulty_hint=difficulty_hint,
                actual_difficulty=env_runner.difficulty,
                serving_mode=self.args.serving_mode,
                model_seed=self.args.model_seed,
            )

        if self.args.serving_mode == "stateless-batched":
            client = StatelessMMEWebsocketClientPolicy(
                self.args.host,
                self.args.port,
                lazy_history_encode=self.args.lazy_history_encode,
                history_transport_dtype=self.args.history_transport_dtype,
            )
        elif self.args.serving_mode == "legacy":
            client = _websocket_client_policy.MMEVLAWebsocketClientPolicy(
                self.args.host, self.args.port
            )
        else:
            raise ValueError(
                f"unsupported serving mode: {self.args.serving_mode}"
            )
        resp = client.reset()
        while not resp.get("reset_finished", False):
            time.sleep(0.1)

        epstate = EpisodeState()
        task_goal, recorder = self.init_episode(
            env_runner, epstate, video_save_dir, trace
        )
        subgoal_predictor.start_episode(epstate, env_runner)        

        img, wrist_img, robot_state = epstate.get_current_obs()
        prompt = task_goal
        success_flag = "unknown"
        subgoal = None
        last_subgoal = None

        while True:
            subgoal_predictor.step(epstate)

            if not epstate.action_plan:
                if epstate.count % self.args.subgoal_keep_period == 0 or last_subgoal is None:
                    subgoal, has_api_error = subgoal_predictor.get_subgoal(
                        epstate.count,
                        subgoal,
                        last_subgoal,
                    )
                else:
                    subgoal = last_subgoal
                    has_api_error = False

                if has_api_error:
                    break

                action_chunk = self.get_action_chunk(
                    client, epstate, img, wrist_img, robot_state, prompt, subgoal, 
                    exec_horizon=self.args.obs_horizon,
                    trace=trace,
                )

                epstate.action_plan.extend(action_chunk)
                epstate.clear_buffers()

                last_subgoal = subgoal

            action = epstate.action_plan.popleft()
            if trace is not None:
                trace.record(
                    "env_action",
                    step=epstate.count,
                    action=trace.array(action, include_values=True),
                )
            obs, stop_flag, success_flag = env_runner.step(action)
            epstate.count += 1

            if epstate.count > self.args.max_steps:
                success_flag = "timeout"
                break

            img, wrist_img, robot_state = obs

            if trace is not None:
                trace.record(
                    "env_observation",
                    step=epstate.count,
                    image=trace.array(img),
                    wrist_image=trace.array(wrist_img),
                    state=trace.array(robot_state, include_values=True),
                    stop=bool(stop_flag),
                    status=success_flag,
                )

            epstate.add_observation(img, wrist_img, robot_state)
            if recorder is not None:
                recorder.record(
                    image=img.copy(),
                    wrist_image=wrist_img.copy(),
                    state=robot_state.copy(),
                    action=action.copy(),
                    subgoal=subgoal,
                )

            if stop_flag:
                break

        client.close()

        if success_flag == "unknown":
            return "unknown"

        video_filename = f"{env_runner.env_id}_ep{env_runner.episode_id}_{success_flag}_{task_goal}_{env_runner.difficulty}.mp4"
        if recorder is not None:
            recorder.save_video(video_filename)

        subgoal_predictor.end_episode(epstate, success_flag)
        if trace is not None:
            trace.record(
                "episode_end",
                steps=epstate.count,
                status=success_flag,
            )
        return success_flag


    def init_episode(
        self,
        env_runner: EnvRunner,
        epstate: EpisodeState,
        video_save_dir: Path,
        trace: Optional[EpisodeTraceRecorder] = None,
    ) -> Tuple[str, Optional[RolloutRecorder]]:
        pre_traj = env_runner.get_init_obs()
        task_goal = pre_traj["task_goal"]

        recorder = (
            RolloutRecorder(video_save_dir, task_goal, fps=30)
            if self.args.video_mode == "save"
            else None
        )

        print(f"task_goal: {task_goal}")

        epstate.image_buffer.extend(pre_traj["images"])
        epstate.wrist_image_buffer.extend(pre_traj["wrist_images"])
        epstate.state_buffer.extend(pre_traj["states"])

        for i in range(len(pre_traj["images"])):
            if recorder is not None:
                recorder.record(
                    image=pre_traj["images"][i].copy(),
                    wrist_image=pre_traj["wrist_images"][i].copy(),
                    state=pre_traj["states"][i].copy(),
                    is_video_demo=env_runner.env_id in TASK_WITH_VIDEO_DEMO and i < len(pre_traj["images"]) - 1,
                    subgoal=None if self.args.subgoal_type is None else "[initializing...]",
                )

        epstate.exec_start_idx = len(epstate.image_buffer) - 1
        if trace is not None:
            trace.record(
                "pretrajectory",
                task_goal=task_goal,
                exec_start_idx=epstate.exec_start_idx,
                images=[trace.array(image) for image in pre_traj["images"]],
                wrist_images=[
                    trace.array(image) for image in pre_traj["wrist_images"]
                ],
                states=trace.array(pre_traj["states"], include_values=True),
            )
        print(f"exec_start_idx: {epstate.exec_start_idx}")
        return task_goal, recorder

    def get_action_chunk(
        self,
        client,
        state: EpisodeState,
        img: np.ndarray,
        wrist_img: np.ndarray,
        robot_state: np.ndarray,
        prompt: str,
        subgoal: Optional[str],
        exec_horizon: int,
        trace: Optional[EpisodeTraceRecorder] = None,
    ) -> list:
        if self.args.use_history:
            buffer = pack_buffer(
                state.image_buffer,
                state.state_buffer,
                state.exec_start_idx,
            )
            if trace is not None:
                trace.record(
                    "add_buffer",
                    inference_index=state.count // exec_horizon,
                    exec_start_idx=state.exec_start_idx,
                    images=trace.array(buffer["images"]),
                    states=trace.array(buffer["state"], include_values=True),
                )
            resp = client.add_buffer(buffer)
            while not resp.get("add_buffer_finished", False):
                time.sleep(0.1)

        element = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": robot_state,
            "prompt": prompt,
        }

        if subgoal is not None:
            element['simple_subgoal'] = subgoal
            element['grounded_subgoal'] = subgoal

        inference_index = state.count // exec_horizon
        if trace is not None:
            trace.record(
                "infer_input",
                inference_index=inference_index,
                image=trace.array(img),
                wrist_image=trace.array(wrist_img),
                state=trace.array(robot_state, include_values=True),
                prompt=prompt,
                subgoal=subgoal,
            )
        response = client.infer(element)
        action_chunk = response["actions"]
        if trace is not None:
            trace.record(
                "infer_output",
                inference_index=inference_index,
                actions=trace.array(action_chunk, include_values=True),
                infer_time_ms=response.get("infer_time_ms"),
            )
        return action_chunk[:exec_horizon]


def setup_save_directory(args: Args) -> Path:
    """Set up and validate save directories."""
    save_dir = (
        Path(args.save_dir)
        / args.policy_name
        / f"ckpt{args.model_ckpt_id}"
        / f"seed{args.model_seed}"
    )

    if args.subgoal_type in SUBGOAL_TYPES:
        if args.use_gemini:
            save_dir = save_dir / "gemini"
        elif args.use_qwenvl:
            save_dir = save_dir / "qwenvl"
        elif args.use_memer:
            save_dir = save_dir / "memer"
        else:
            save_dir = save_dir / "oracle"

    if save_dir.exists():
        if args.overwrite:
            shutil.rmtree(save_dir)
            print(f"we will overwrite the evaluation at {save_dir}")
        else:
            print("we will resume the evaluation")

    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def setup_log_dict(save_dir: Path, args: Args) -> dict:
    if os.path.exists(save_dir / "progress.json"):
        with open(save_dir / "progress.json", "r") as f:
            log_dict = json.load(f)

    elif os.path.exists(save_dir / "log.json"):
        with open(save_dir / "log.json", "r") as f:
            log_dict = json.load(f)
        log_dict.pop("success_rate", None)
        log_dict.pop("total_success_rate", None)
    else:
        log_dict = {}

    for task_name in log_dict:
        error_list = []
        for k, v in log_dict[task_name].items():
            if v == "error":
                error_list.append(k)
        for k in error_list:
            log_dict[task_name].pop(k)

    if args.re_eval_tasks:
        for task_name in args.re_eval_tasks.split(","):
            if task_name in log_dict:
                del log_dict[task_name]
                os.system(f"rm -f {save_dir / 'videos' / f'{task_name}_ep*.mp4'}")

    with open(save_dir / "progress.json", "w") as f:
        json.dump(log_dict, f, indent=2)

    return log_dict


def claim_episode(work_queue_dir: Path, worker_id: int) -> tuple[Path, dict] | None:
    """Atomically claim an owned episode, then steal after the local tail."""
    pending_dir = work_queue_dir / "pending"
    running_dir = work_queue_dir / "running"

    own_dir = pending_dir / f"worker{worker_id:03d}"
    if own_dir.is_dir():
        steal_dirs = sorted(pending_dir.glob("worker*"))
        offset = worker_id % len(steal_dirs)
        claim_dirs = [own_dir] + steal_dirs[offset:] + steal_dirs[:offset]
    else:
        claim_dirs = [pending_dir]

    seen_dirs = set()
    for claim_dir in claim_dirs:
        if claim_dir in seen_dirs:
            continue
        seen_dirs.add(claim_dir)
        for pending_path in sorted(claim_dir.glob("*.json")):
            running_path = running_dir / (
                f"worker{worker_id:03d}_pid{os.getpid()}__{pending_path.name}"
            )
            try:
                os.replace(pending_path, running_path)
            except FileNotFoundError:
                # Another evaluator won this claim between glob() and rename().
                continue
            return running_path, json.loads(running_path.read_text())
    return None


def finish_episode_claim(work_queue_dir: Path, running_path: Path) -> None:
    job_name = running_path.name.split("__", 1)[-1]
    os.replace(running_path, work_queue_dir / "done" / job_name)


def write_progress(save_dir: Path, log_dict: dict) -> None:
    progress_path = save_dir / "progress.json"
    temporary_path = progress_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(log_dict, indent=2))
    os.replace(temporary_path, progress_path)


def evaluate_work_queue(
    args: Args,
    save_dir: Path,
    video_save_dir: Path,
    log_dict: dict,
) -> None:
    """Drain a shared atomic episode queue with one persistent evaluator."""
    work_queue_dir = Path(args.work_queue_dir)
    subgoal_predictor = build_subgoal_predictor(args, save_dir)
    evaluator = EpisodeEvaluator(args, save_dir)
    env_runners: dict[str, EnvRunner] = {}
    timing_path = save_dir / "episode_timings.jsonl"

    while (claim := claim_episode(work_queue_dir, args.worker_id)) is not None:
        running_path, job = claim
        task_name = str(job["task"])
        episode_id = int(job["episode_id"])
        log_dict.setdefault(task_name, {})

        started = time.monotonic()
        success_flag = "unknown"
        env_runner = env_runners.get(task_name)
        if env_runner is None:
            env_runner = EnvRunner(
                task_name, video_save_dir, max_steps=args.max_steps
            )
            env_runners[task_name] = env_runner

        try:
            env_runner.make_env(episode_id)
            print(
                f"\n[robomme] worker {args.worker_id} claimed "
                f"{task_name} episode {episode_id}"
            )
            success_flag = evaluator.eval_each_episode(
                env_runner, subgoal_predictor, video_save_dir
            )
            log_dict[task_name][str(episode_id)] = (
                "error" if success_flag == "unknown"
                else success_flag == "success"
            )
        except Exception as exc:
            print(
                f"Error evaluating episode {episode_id} for task "
                f"{task_name}: {exc}"
            )
            log_dict[task_name][str(episode_id)] = "error"
        finally:
            env_runner.close_env()

        write_progress(save_dir, log_dict)
        elapsed = time.monotonic() - started
        with timing_path.open("a") as timing_file:
            timing_file.write(json.dumps({
                "task": task_name,
                "episode_id": episode_id,
                "seconds": elapsed,
                "success_flag": success_flag,
                "estimated_weight": job.get("weight"),
            }) + "\n")
        finish_episode_claim(work_queue_dir, running_path)

    final_rates = {
        task: sum(value is True for value in episodes.values()) / len(episodes)
        for task, episodes in log_dict.items()
        if episodes
    }
    (save_dir / "log.json").write_text(json.dumps({
        "success_rate": final_rates,
        "total_success_rate": (
            sum(final_rates.values()) / len(final_rates) if final_rates else 0.0
        ),
    }, indent=2))


def evaluate(args: Args):
    """Main evaluation function."""
    check_args(args)

    save_dir = setup_save_directory(args)
    video_save_dir = save_dir / "videos"

    log_dict = setup_log_dict(save_dir, args)

    if args.work_queue_dir:
        evaluate_work_queue(args, save_dir, video_save_dir, log_dict)
        return

    if args.only_tasks:
        task_names = args.only_tasks.split(",")
    else:
        task_names = TASK_NAME_LIST

    if args.exclude_tasks:
        task_names = [task_name for task_name in task_names if task_name not in args.exclude_tasks.split(",")]
        for task in args.exclude_tasks.split(","):
            log_dict[task] = {str(i): False for i in range(50)}

    subgoal_predictor = build_subgoal_predictor(args, save_dir)
    evaluator = EpisodeEvaluator(args, save_dir)
    selected_episode_ids = None
    if args.episode_ids:
        selected_episode_ids = {
            int(value.strip())
            for value in args.episode_ids.split(",")
            if value.strip()
        }

    while not os.path.exists(save_dir / "log.json"):
        for task_name in task_names:
            if task_name not in log_dict:
                log_dict[task_name] = {}

            env_runner = EnvRunner(task_name, video_save_dir, max_steps=args.max_steps)
            num_episodes = min(env_runner.num_episodes, args.num_episodes)

            success_flag = "unknown"

            for episode_id in range(num_episodes):
                if (
                    selected_episode_ids is not None
                    and episode_id not in selected_episode_ids
                ):
                    continue
                if str(episode_id) in log_dict[task_name]:
                    print(f"[robomme] episode {episode_id} already evaluated, skipping...")
                    continue

                env_runner.make_env(episode_id)
                print(f"\n[robomme] env for task {task_name} episode {episode_id} setup finished")

                try:
                    success_flag = evaluator.eval_each_episode(env_runner, subgoal_predictor, video_save_dir)
                    if success_flag == "unknown":
                        log_dict[task_name][episode_id] = "error"
                    else:
                        log_dict[task_name][episode_id] = success_flag == "success"
                except Exception as e:
                    print(f"Error evaluating episode {episode_id} for task {task_name}: {e}")
                    log_dict[task_name][episode_id] = "error"

                env_runner.close_env()
                with open(save_dir / "progress.json", "w") as f:
                    json.dump(log_dict, f, indent=2)

                if success_flag == "unknown":
                    print("API calling error, aborting...")
                    return

            del env_runner
            time.sleep(1)

        try:
            final_results = {}
            final_results["success_rate"] = {
                task_name: sum(log_dict[task_name].values()) / len(log_dict[task_name].values())
                for task_name in log_dict.keys()
            }
            final_results["total_success_rate"] = (
                sum(final_results["success_rate"].values()) / len(final_results["success_rate"].values())
            )
            with open(save_dir / "log.json", "w") as f:
                json.dump(final_results, f, indent=2)
        except Exception as e:
            print(f"Error saving final results: {e}")
            time.sleep(1)


if __name__ == "__main__":
    import tyro
    tyro.cli(evaluate)
