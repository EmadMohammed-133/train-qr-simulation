from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import simpy


PAX_COLUMNS = [
    "group_id",
    "size",
    "desired_time",
    "pref_train",
    "final_train",
    "station_arrival",
    "start_service",
    "end_service",
    "wait_time",
    "shift_min",
    "missed_flag",
    "notified",
    "status",
]

TRAIN_COLUMNS = [
    "train_id",
    "dep",
    "seats",
    "booked",
    "boarded",
    "standing",
    "load_factor",
    "empty_seats",
    "denied",
]


@dataclass
class SimulationMonitor:
    records: list[dict[str, Any]]

    def __init__(self) -> None:
        self.records = []

    def log(self, event_type: str, time: float, payload: dict[str, Any] | None = None) -> None:
        self.records.append(
            {
                "event": event_type,
                "time": float(time),
                "payload": payload or {},
            }
        )


def _build_trains(config: dict[str, Any]) -> list[dict[str, Any]]:
    network_cfg = config.get("network", {})
    departures = network_cfg.get("departures", [])
    seats = int(network_cfg.get("seats", 500))

    trains: list[dict[str, Any]] = []
    for idx, dep in enumerate(departures):
        trains.append(
            {
                "train_id": f"T{idx + 1:02d}",
                "dep": float(dep),
                "seats": seats,
                "booked": 0,
                "boarded": 0,
                "standing": 0,
                "load_factor": 0.0,
                "empty_seats": seats,
                "denied": 0,
            }
        )
    return trains


def _build_resources(env: simpy.Environment, config: dict[str, Any]) -> dict[str, simpy.Resource]:
    res_cfg = config.get("resources", {})
    windows_cap = int(res_cfg.get("windows", 12))
    gates_cap = int(res_cfg.get("gates", 4))
    return {
        "windows": simpy.Resource(env, capacity=windows_cap),
        "gates": simpy.Resource(env, capacity=gates_cap),
    }


def _generate_stub_groups(
    config: dict[str, Any], rng: np.random.Generator
) -> list[dict[str, Any]]:
    departures = config.get("network", {}).get("departures", [0, 60, 120])
    size_probs = config.get("groups", {}).get("size_probs", [0.50, 0.25, 0.13, 0.12])
    sizes = np.arange(1, len(size_probs) + 1)

    n_groups = int(config.get("_stub_groups", 25))
    groups: list[dict[str, Any]] = []

    for g_idx in range(1, n_groups + 1):
        size = int(rng.choice(sizes, p=size_probs))
        pref_idx = int(rng.integers(0, len(departures)))
        pref_dep = float(departures[pref_idx])
        desired_time = max(0.0, pref_dep - 20.0)
        station_arrival = max(0.0, pref_dep - float(rng.uniform(10.0, 35.0)))

        groups.append(
            {
                "group_id": g_idx,
                "size": size,
                "desired_time": desired_time,
                "pref_train": f"T{pref_idx + 1:02d}",
                "final_train": None,
                "station_arrival": station_arrival,
                "start_service": None,
                "end_service": None,
                "wait_time": 0.0,
                "shift_min": 0.0,
                "missed_flag": False,
                "notified": False,
                "status": "rejected",
            }
        )
    return groups


def _passenger_process(
    env: simpy.Environment,
    group: dict[str, Any],
    policy_name: str,
    trains_by_id: dict[str, dict[str, Any]],
    resources: dict[str, simpy.Resource],
    monitor: SimulationMonitor,
    rng: np.random.Generator,
) -> Any:
    arrival = float(group["station_arrival"])
    if arrival > env.now:
        yield env.timeout(arrival - env.now)

    pref_train = trains_by_id.get(str(group["pref_train"]))

    if policy_name == "baseline":
        with resources["windows"].request() as req:
            start_t = env.now
            yield req
            wait_t = env.now - start_t
            service_t = float(max(0.1, rng.normal(2.0, 0.5)))
            yield env.timeout(service_t)
            end_t = env.now

        group["start_service"] = start_t
        group["end_service"] = end_t
        group["wait_time"] = wait_t

        if pref_train is not None and end_t <= pref_train["dep"]:
            pref_train["booked"] += group["size"]
            pref_train["boarded"] += group["size"]
            group["final_train"] = pref_train["train_id"]
            group["status"] = "boarded"
            monitor.log("boarded_baseline", env.now, {"group_id": group["group_id"]})
        else:
            group["missed_flag"] = True
            group["status"] = "lost"
            monitor.log("missed_baseline", env.now, {"group_id": group["group_id"]})
    else:
        with resources["gates"].request() as req:
            start_t = env.now
            yield req
            wait_t = env.now - start_t
            gate_t = float(max(0.05, group["size"] * rng.normal(0.1, 0.02)))
            yield env.timeout(gate_t)
            end_t = env.now

        group["start_service"] = start_t
        group["end_service"] = end_t
        group["wait_time"] = wait_t

        if pref_train is not None and (pref_train["booked"] + group["size"]) <= pref_train["seats"]:
            pref_train["booked"] += group["size"]
            pref_train["boarded"] += group["size"]
            group["final_train"] = pref_train["train_id"]
            group["status"] = "boarded"
            monitor.log("boarded_qr", env.now, {"group_id": group["group_id"], "policy": policy_name})
        else:
            if policy_name == "qr_realloc":
                group["notified"] = True
            group["status"] = "rejected"
            monitor.log("rejected_qr", env.now, {"group_id": group["group_id"], "policy": policy_name})


def _finalize_trains(trains: list[dict[str, Any]]) -> pd.DataFrame:
    for tr in trains:
        seats = max(1, int(tr["seats"]))
        boarded = int(tr["boarded"])
        tr["standing"] = max(0, boarded - seats)
        tr["load_factor"] = boarded / seats
        tr["empty_seats"] = max(0, seats - boarded)
    return pd.DataFrame(trains, columns=TRAIN_COLUMNS)


def run_simulation(config: dict[str, Any], seed: int) -> tuple[pd.DataFrame, pd.DataFrame, SimulationMonitor]:
    rng = np.random.default_rng(seed)
    day_minutes = float(config.get("sim", {}).get("day_minutes", 1140))
    policy_name = str(config.get("policy", {}).get("name", "baseline"))

    env = simpy.Environment()
    monitor = SimulationMonitor()
    trains = _build_trains(config)
    trains_by_id = {t["train_id"]: t for t in trains}
    resources = _build_resources(env, config)

    groups = _generate_stub_groups(config, rng)
    for grp in groups:
        env.process(
            _passenger_process(
                env=env,
                group=grp,
                policy_name=policy_name,
                trains_by_id=trains_by_id,
                resources=resources,
                monitor=monitor,
                rng=rng,
            )
        )

    env.run(until=day_minutes)

    pax_df = pd.DataFrame(groups, columns=PAX_COLUMNS)
    train_df = _finalize_trains(trains)
    return pax_df, train_df, monitor
