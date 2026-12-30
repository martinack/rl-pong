
import csv
from pathlib import Path
from typing import Sequence


class Reporter:

    training_fieldnames = [
        "seed",
        "training_decisions",
        "training_episodes",
        "episode",
        "episode_complete",
        "steps",
        "reward",
        "loss",
        "epsilon",
    ]

    evaluation_fieldnames = [
        "seed",
        "training_decisions",
        "training_episodes",
        "evaluation_score",
        "evaluation_point",
        "break_even_status",
        "episode",
        "epsilon",
        "episodes",
        "mean_reward",
        "median_reward",
        "ci_lower",
        "ci_upper",
    ]

    def __init__(self, report: str, write_size: int = 100, seed: int | None = None):
        self.report = report
        self.seed = seed
        self.record_buffer = []
        self.write_size = write_size
        self.report_path = f"reports/{self.report}.csv"
        self.evaluation_report_path = f"reports/{self.report}-evaluation.csv"
        self.training_decisions = 0
        self.training_episodes = 0
        self.training_decisions_by_episode: dict[int, int] = {}
        self.break_even_reached = False

        report_path_obj = Path(self.report_path)
        self._ensure_training_report(report_path_obj)
        self._load_break_even_status()

    def record(
        self,
        episode,
        steps,
        reward,
        loss,
        agent,
        *,
        training_decisions: int | None = None,
        training_episodes: int | None = None,
        episode_complete: bool = True,
    ):
        self.training_decisions = (
            self.training_decisions + steps
            if training_decisions is None
            else training_decisions
        )
        completed = episode if training_episodes is None else training_episodes
        self.training_episodes = completed
        self.training_decisions_by_episode[episode] = self.training_decisions

        self.record_buffer.append(
            {
                "seed": self.seed if self.seed is not None else "",
                "training_decisions": self.training_decisions,
                "training_episodes": completed,
                "episode": episode,
                "episode_complete": episode_complete,
                "steps": steps,
                "reward": reward,
                "loss": loss,
                "epsilon": getattr(agent, "epsilon", ""),
            }
        )

        if len(self.record_buffer) >= self.write_size:
            self._write_buffer()

    def flush(self):
        self._write_buffer()

    def record_evaluation(
        self,
        epsilon: float,
        episode_rewards: Sequence[float],
        mean_reward: float,
        median_reward: float,
        ci_lower: float,
        ci_upper: float,
        episode: int | None = None,
        training_decisions: int | None = None,
        training_episodes: int | None = None,
    ) -> None:
        evaluation_path = Path(self.evaluation_report_path)
        self._ensure_evaluation_report(evaluation_path)
        self.break_even_reached = self.break_even_reached or mean_reward >= 0

        with evaluation_path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.evaluation_fieldnames)
            writer.writerow(
                {
                    "seed": self.seed if self.seed is not None else "",
                    "training_decisions": (
                        self.training_decisions
                        if training_decisions is None
                        else training_decisions
                    ),
                    "training_episodes": (
                        training_episodes
                        if training_episodes is not None
                        else episode if episode is not None else ""
                    ),
                    "evaluation_score": mean_reward,
                    "evaluation_point": (
                        self.training_decisions
                        if training_decisions is None
                        else training_decisions
                    ),
                    "break_even_status": self.break_even_reached,
                    "episode": episode if episode is not None else "",
                    "epsilon": epsilon,
                    "episodes": len(episode_rewards),
                    "mean_reward": mean_reward,
                    "median_reward": median_reward,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                }
            )

    def _ensure_training_report(self, report_path: Path) -> None:
        if not report_path.exists():
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open("w", newline="") as file:
                self._create_writer(file).writeheader()
            return

        with report_path.open(newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            if reader.fieldnames == self.training_fieldnames:
                for row in rows:
                    episode = int(row["episode"])
                    decisions = int(row["training_decisions"])
                    self.training_decisions_by_episode[episode] = decisions
                if rows:
                    self.training_decisions = int(rows[-1]["training_decisions"])
                    self.training_episodes = int(rows[-1]["training_episodes"])
                return

        cumulative_decisions = 0
        with report_path.open("w", newline="") as file:
            writer = self._create_writer(file)
            writer.writeheader()
            for row in rows:
                episode = int(row["episode"])
                cumulative_decisions += int(row["steps"])
                self.training_decisions_by_episode[episode] = cumulative_decisions
                writer.writerow(
                    {
                        "seed": self.seed if self.seed is not None else row.get("seed", ""),
                        "training_decisions": cumulative_decisions,
                        "training_episodes": episode,
                        "episode_complete": row.get("episode_complete", "True"),
                        **{
                            field: row.get(field, "")
                            for field in self.training_fieldnames
                            if field not in {
                                "seed",
                                "training_decisions",
                                "training_episodes",
                                "episode_complete",
                            }
                        },
                    }
                )
        self.training_decisions = cumulative_decisions
        if rows:
            self.training_episodes = int(
                rows[-1].get("training_episodes", rows[-1]["episode"])
            )

    def _ensure_evaluation_report(self, evaluation_path: Path) -> None:
        if not evaluation_path.exists():
            evaluation_path.parent.mkdir(parents=True, exist_ok=True)
            with evaluation_path.open("w", newline="") as file:
                csv.DictWriter(file, fieldnames=self.evaluation_fieldnames).writeheader()
            return

        with evaluation_path.open(newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames == self.evaluation_fieldnames:
                return
            legacy_rows = list(reader)

        break_even_reached = False
        with evaluation_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.evaluation_fieldnames)
            writer.writeheader()
            for row in legacy_rows:
                episode_text = row.get("episode", "")
                episode = int(episode_text) if episode_text else None
                score_text = row.get("mean_reward", "")
                if score_text:
                    break_even_reached = break_even_reached or float(score_text) >= 0
                evaluation_point = (
                    self.training_decisions_by_episode.get(episode, "")
                    if episode is not None
                    else ""
                )
                writer.writerow(
                    {
                        "seed": self.seed if self.seed is not None else row.get("seed", ""),
                        "training_decisions": evaluation_point,
                        "training_episodes": episode_text,
                        "evaluation_score": score_text,
                        "evaluation_point": evaluation_point,
                        "break_even_status": break_even_reached,
                        **{
                            field: row.get(field, "")
                            for field in self.evaluation_fieldnames
                            if field not in {
                                "seed",
                                "training_decisions",
                                "training_episodes",
                                "evaluation_score",
                                "evaluation_point",
                                "break_even_status",
                            }
                        },
                    }
                )

    def _load_break_even_status(self) -> None:
        evaluation_path = Path(self.evaluation_report_path)
        if not evaluation_path.exists():
            return
        self._ensure_evaluation_report(evaluation_path)
        with evaluation_path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        if rows:
            self.break_even_reached = (
                rows[-1]["break_even_status"].strip().lower() == "true"
            )

    def _write_buffer(self):
        with open(self.report_path, "a", newline="") as file:
            writer = self._create_writer(file)

            for record in self.record_buffer:
                writer.writerow(record)

            file.flush()

        self.record_buffer = []

    def _create_writer(self, file):
        return csv.DictWriter(file, fieldnames=self.training_fieldnames)
