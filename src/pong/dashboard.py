"""Local Streamlit dashboard for a config-selected DQN experiment."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from typing import Any

from pong.config import ConfigError, ExperimentConfig, load_experiment_config
from pong.runtime import EvaluationControls, read_runtime_status, runtime_paths, write_runtime_controls


def read_evaluation_rows(agent_name: str) -> tuple[list[dict[str, float | int]], int]:
    """Return valid evaluation rows and the number of malformed rows skipped."""
    runtime_paths(agent_name)  # validates the agent name before resolving a path
    report_path = Path("reports") / f"{agent_name}-evaluation.csv"
    rows: list[dict[str, float | int]] = []
    skipped = 0
    try:
        with report_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                try:
                    rows.append(
                        {
                            "episode": int(row["episode"]),
                            "training_decisions": int(row["training_decisions"]),
                            "mean_reward": float(row["mean_reward"]),
                            "ci_lower": float(row["ci_lower"]),
                            "ci_upper": float(row["ci_upper"]),
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    skipped += 1
    except FileNotFoundError:
        return [], 0
    return rows, skipped


def read_training_rows(
    agent_name: str,
) -> tuple[list[dict[str, float | int | None]], int]:
    """Return valid training rows and the number of malformed rows skipped."""
    runtime_paths(agent_name)  # validates the agent name before resolving a path
    report_path = Path("reports") / f"{agent_name}.csv"
    rows: list[dict[str, float | int | None]] = []
    skipped = 0
    try:
        with report_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                try:
                    loss = row.get("loss", "")
                    rows.append(
                        {
                            "episode": int(row["episode"]),
                            "training_decisions": int(row.get("training_decisions", 0)),
                            "episode_complete": row.get(
                                "episode_complete", "True"
                            ).strip().lower() == "true",
                            "reward": float(row["reward"]),
                            "loss": float(loss) if loss not in {None, ""} else None,
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    skipped += 1
    except FileNotFoundError:
        return [], 0
    return rows, skipped


def training_loss_averages(
    rows: list[dict[str, float | int | None]], window: int = 50
) -> dict[str, float | None]:
    """Calculate overall and trailing averages from completed training calls."""
    losses = [float(row["loss"]) for row in rows if row["loss"] is not None]
    return {
        "loss_overall": _mean(losses),
        "loss_recent": _mean(losses[-window:]),
    }


def evaluation_reward_averages(
    rows: list[dict[str, float | int]], window: int = 50
) -> dict[str, float | None]:
    rewards = [float(row["mean_reward"]) for row in rows]
    return {
        "reward_overall": _mean(rewards),
        "reward_recent": _mean(rewards[-window:]),
    }


def _add_play_reward_rolling_average(
    figure: Any,
    rows: list[dict[str, float | int | None]],
    *,
    window: int = 50,
) -> None:
    """Overlay the rolling normal-play reward without mixing it into evaluation data."""
    if not rows:
        return
    rewards = [float(row["reward"]) for row in rows]
    figure.add_scatter(
        x=[int(row["training_decisions"]) for row in rows],
        y=_rolling_average(rewards, window),
        mode="lines",
        line={
            "color": "#9467bd",
            "dash": "dot",
            "width": 2,
            "shape": "spline",
            "smoothing": 0.7,
        },
        name=f"Play · last {window} episodes",
    )


def _add_evaluation_averages(
    figure: Any,
    agent_name: str,
    rows: list[dict[str, float | int]],
    *,
    window: int = 50,
) -> None:
    """Add overall and trailing reward averages for one evaluation series."""
    if not rows:
        return

    rewards = [float(row["mean_reward"]) for row in rows]
    running_average = _rolling_average(rewards, window)
    overall_average = _mean(rewards)
    figure.add_scatter(
        x=[int(row["training_decisions"]) for row in rows],
        y=running_average,
        mode="lines",
        line={"color": "#2ca02c", "width": 3},
        name=f"{agent_name} · last {window} evaluations",
    )
    if overall_average is not None:
        figure.add_hline(
            y=overall_average,
            line={"color": "#2ca02c", "dash": "dash", "width": 2},
            annotation_text=f"{agent_name} overall: {overall_average:.2f}",
            annotation_position="top left",
        )


def evaluation_figure(
    active_agent: str,
    active_rows: list[dict[str, float | int]],
    baseline_agent: str | None,
    baseline_rows: list[dict[str, float | int]],
    *,
    baseline_display: str = "Confidence band",
    play_rows: list[dict[str, float | int | None]] | None = None,
):
    import plotly.graph_objects as go

    figure = go.Figure()
    if baseline_agent is not None and baseline_rows:
        if baseline_display == "Flat average":
            _add_baseline_average(figure, baseline_agent, baseline_rows)
        else:
            _add_agent_series(
                figure,
                baseline_agent,
                baseline_rows,
                "#ff7f0e",
                0.10,
                show_bounds=False,
            )
    # Add the active experiment last so its CI band and line remain on top of
    # the baseline when their rewards overlap.
    _add_agent_series(
        figure,
        active_agent,
        active_rows,
        "#1f77b4",
        0.30,
        show_bounds=True,
    )
    _add_evaluation_averages(figure, active_agent, active_rows)
    if play_rows is not None:
        _add_play_reward_rolling_average(figure, play_rows)
    figure.update_layout(
        title="Greedy evaluation reward",
        xaxis_title="Training decisions",
        yaxis_title="Mean total episode reward",
        template="plotly_white",
        legend_title="Agent",
        hovermode="x unified",
    )
    return figure


def _add_agent_series(
    figure: Any,
    agent_name: str,
    rows: list[dict[str, float | int]],
    color: str,
    opacity: float,
    *,
    show_bounds: bool,
) -> None:
    if not rows:
        return
    x = [int(row["training_decisions"]) for row in rows]
    lower = [row["ci_lower"] for row in rows]
    upper = [row["ci_upper"] for row in rows]
    means = [row["mean_reward"] for row in rows]
    figure.add_scatter(
        x=x,
        y=lower,
        mode="lines",
        line={"width": 1 if show_bounds else 0, "color": color, "dash": "dot"},
        hoverinfo="skip",
        showlegend=False,
        name=f"{agent_name} CI lower",
    )
    figure.add_scatter(
        x=x,
        y=upper,
        mode="lines",
        line={"width": 1 if show_bounds else 0, "color": color, "dash": "dot"},
        fill="tonexty",
        fillcolor=_rgba(color, opacity),
        hoverinfo="skip",
        showlegend=False,
        name=f"{agent_name} 95% CI",
    )
    figure.add_scatter(
        x=x,
        y=means,
        mode="lines+markers",
        line={"color": color},
        name=agent_name,
        customdata=[[row["episode"]] for row in rows],
        hovertemplate=(
            "Training decisions %{x}<br>"
            "Episode %{customdata[0]}<br>"
            "Mean reward %{y:.2f}<extra>%{fullData.name}</extra>"
        ),
    )


def _add_baseline_average(
    figure: Any,
    agent_name: str,
    rows: list[dict[str, float | int]],
) -> None:
    average = sum(float(row["mean_reward"]) for row in rows) / len(rows)
    figure.add_hline(
        y=average,
        line={"color": "#ff7f0e", "dash": "dash", "width": 2},
        annotation_text=f"{agent_name} average: {average:.2f}",
        annotation_position="top left",
    )


def _cumulative_episode_numbers(
    rows: list[dict[str, float | int | None]],
) -> tuple[list[int], list[int]]:
    """Convert episode resets in an append-only report into a single timeline."""
    cumulative_episodes: list[int] = []
    run_numbers: list[int] = []
    offset = 0
    run = 1
    previous_episode: int | None = None

    for row in rows:
        episode = int(row["episode"])
        if previous_episode is not None and episode <= previous_episode:
            offset += previous_episode
            run += 1
        cumulative_episodes.append(offset + episode)
        run_numbers.append(run)
        previous_episode = episode

    return cumulative_episodes, run_numbers


def _rolling_average(values: list[float], window: int) -> list[float]:
    if window <= 0:
        raise ValueError("window must be positive")
    averages: list[float] = []
    total = 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        averages.append(total / min(index + 1, window))
    return averages


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rgba(hex_color: str, opacity: float) -> str:
    rgb = tuple(int(hex_color[index : index + 2], 16) for index in (1, 3, 5))
    return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {opacity})"


def runtime_duration(status: dict[str, Any] | None) -> str:
    if not status or not isinstance(status.get("started_at"), str):
        return "—"
    try:
        started_at = datetime.fromisoformat(status["started_at"])
    except ValueError:
        return "—"
    seconds = max(0, int((datetime.now(timezone.utc) - started_at).total_seconds()))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def run_dashboard() -> None:
    """Console-script entry point that delegates to Streamlit's runner."""
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    from streamlit.web import cli as streamlit_cli

    sys.argv = [
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--",
        *sys.argv[1:],
    ]
    sys.exit(streamlit_cli.main())


def main() -> None:
    import streamlit as st

    parser = argparse.ArgumentParser(description="Monitor a config-driven Pong DQN run.")
    parser.add_argument("--config", required=True, help="Experiment JSON or YAML config.")
    args = parser.parse_args()
    try:
        config = load_experiment_config(args.config)
    except ConfigError as error:
        st.error(f"Configuration error: {error}")
        st.stop()

    st.set_page_config(page_title=f"Pong · {config.agent_name}", layout="wide")
    st.title(f"Pong DQN · {config.agent_name}")

    with st.expander("Experiment settings"):
        st.json(asdict(config))

    @st.fragment(run_every=2)
    def live_dashboard() -> None:
        _render_live_dashboard(st, config)

    live_dashboard()


def _render_live_dashboard(st: Any, config: ExperimentConfig) -> None:
    status = read_runtime_status(config.agent_name)
    state = status.get("state", "unavailable") if status else "unavailable"
    last_episode = status.get("last_episode") if status else None
    if not isinstance(last_episode, dict):
        last_episode = {}

    metrics = st.columns(6)
    metrics[0].metric("State", state)
    metrics[1].metric("Started", status.get("started_at", "—") if status else "—")
    metrics[2].metric("Runtime", runtime_duration(status))
    metrics[3].metric(
        "Decisions",
        f"{status.get('completed_decisions', 0)}/{status.get('configured_decisions', config.run.decisions)}"
        if status
        else f"0/{config.run.decisions}",
    )
    metrics[4].metric("Optimizer steps", status.get("optimizer_steps", 0) if status else 0)
    metrics[5].metric("Epsilon", _format_number(status.get("epsilon")) if status else "—")

    latest = st.columns(2)
    latest[0].metric("Latest reward", _format_number(last_episode.get("reward")))
    latest[1].metric("Latest loss", _format_number(last_episode.get("loss")))

    active_rows, active_skipped = read_evaluation_rows(config.agent_name)
    training_rows, training_skipped = read_training_rows(config.agent_name)
    reward_averages = evaluation_reward_averages(active_rows)
    loss_averages = training_loss_averages(training_rows)
    training_metrics = st.columns(4)
    training_metrics[0].metric("Overall evaluation reward", _format_number(reward_averages["reward_overall"]))
    training_metrics[1].metric("Evaluation reward · last 50", _format_number(reward_averages["reward_recent"]))
    training_metrics[2].metric("Overall training loss", _format_number(loss_averages["loss_overall"]))
    training_metrics[3].metric("Loss · last 50 trainings", _format_number(loss_averages["loss_recent"]))

    baseline_name = config.dashboard.baseline_agent
    baseline_rows: list[dict[str, float | int]] = []
    baseline_skipped = 0
    if baseline_name:
        baseline_rows, baseline_skipped = read_evaluation_rows(baseline_name)

    baseline_display = "Confidence band"
    if baseline_name and baseline_rows:
        baseline_display = st.radio(
            "Baseline display",
            ("Confidence band", "Flat average"),
            horizontal=True,
        )

    if active_rows or baseline_rows:
        st.plotly_chart(
            evaluation_figure(
                config.agent_name,
                active_rows,
                baseline_name,
                baseline_rows,
                baseline_display=baseline_display,
                play_rows=training_rows,
            ),
            use_container_width=True,
        )
    else:
        st.info("No evaluation results have been recorded yet.")

    skipped = active_skipped + baseline_skipped + training_skipped
    if skipped:
        st.warning(f"Skipped {skipped} incomplete or malformed evaluation row(s).")
    if baseline_name and not baseline_rows:
        st.info(f"Baseline '{baseline_name}' has no readable evaluation report yet.")
    if status and status.get("control_error"):
        st.warning(str(status["control_error"]))
    if status and status.get("error"):
        st.error(str(status["error"]))

    running = state == "running"
    current = _controls_from_status(status, config)
    st.subheader("Evaluation controls")
    if not running:
        st.info("Controls are available only while this experiment is running.")
    with st.form("evaluation-controls"):
        st.caption(
            f"Protocol: evaluation enabled every "
            f"{current.interval_decisions:,} decisions, "
            f"{current.episodes} games (fixed)."
        )
        watch = st.toggle(
            "Watch each evaluation in a local Gym window",
            value=current.watch,
            disabled=not running,
        )
        submitted = st.form_submit_button("Apply", disabled=not running)

    if submitted:
        try:
            write_runtime_controls(
                config.agent_name,
                str(status["run_id"]),
                EvaluationControls(
                    active=current.active,
                    interval_decisions=current.interval_decisions,
                    episodes=current.episodes,
                    watch=watch,
                ),
            )
        except (KeyError, ValueError) as error:
            st.error(f"Could not update controls: {error}")
        else:
            st.success("Evaluation controls will apply at the next training boundary.")


def _controls_from_status(
    status: dict[str, Any] | None, config: ExperimentConfig
) -> EvaluationControls:
    if status and isinstance(status.get("evaluation"), dict):
        try:
            return EvaluationControls(**status["evaluation"])
        except (TypeError, ValueError):
            pass
    return EvaluationControls(
        active=config.evaluation.active,
        interval_decisions=config.evaluation.interval_decisions,
        episodes=config.evaluation.episodes,
    )


def _format_number(value: Any) -> str:
    return "—" if value is None else f"{float(value):.4f}"


if __name__ == "__main__":
    main()
