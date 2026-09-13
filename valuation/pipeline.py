"""
Reusable pipeline for the World-Cup-Final VAEP / Expected-VAEP / pass-prob / xG demo.

Everything here is deliberately transparent and self-contained so the notebook can
narrate each step. It is faithful to the design doc (VLM_VAEP_design_doc.docx):

  * VAEP supplies the value currency  V(state) = P_score - P_concede   (socceraction)
  * xG supplies the shot term                                          (our own model)
  * a pass-success model supplies P_success(i) from 360 freeze-frames  (our own model)
  * Expected-VAEP combines them with the EV formulas in section 2.3

We train our own xG / pass models (rather than pulling in soccer_xg / un-xPass) so the
notebook is reproducible from this repo alone; the design doc names those libraries as
the production choice and we mirror their *inputs and outputs*, not their internals.
"""
from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import socceraction.spadl as spadl
import socceraction.vaep.features as fs
import socceraction.vaep.labels as lab
from socceraction.data.statsbomb import StatsBombLoader
from socceraction.vaep import VAEP

# Path to the StatsBomb open-data `data/` folder (events, lineups, three-sixty).
# Override with the STATSBOMB_DATA env var; defaults to an `open-data/data` clone
# at the repo root.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get(
    "STATSBOMB_DATA",
    os.path.join(REPO_ROOT, "open-data", "data"),
)
import bench_config

# The competition being evaluated. Defaults to FIFA World Cup 2022; SDB_BENCH=women
# switches it to the FIFA Women's World Cup 2023 (see bench_config.py).
COMP_ID, SEASON_ID = bench_config.EVAL_COMP_ID, bench_config.EVAL_SEASON_ID
FINAL_ID = 3869685                     # Argentina 3 - 3 France (a.e.t., 4-2 pens)

# StatsBomb pitch -> SPADL pitch scaling (120x80 -> 105x68)
SB_X, SB_Y = 120.0, 80.0
SP_X, SP_Y = spadl.config.field_length, spadl.config.field_width
GOAL = np.array([SP_X, SP_Y / 2.0])    # right-hand goal mouth in SPADL coords


SPADL_COLS = [
    "game_id", "original_event_id", "period_id", "time_seconds", "team_id",
    "player_id", "start_x", "start_y", "end_x", "end_y", "type_id", "result_id",
    "bodypart_id", "action_id", "type_name", "result_name", "bodypart_name",
]


def spadl_only(actions):
    """Plain SPADL columns (drops merged extras like freeze frames) for VAEP."""
    return actions[SPADL_COLS].copy()


def make_loader() -> StatsBombLoader:
    return StatsBombLoader(getter="local", root=DATA_ROOT)


# Hand-friendly short names for the players who matter in the narrative.
_SHORT = {
    "Lionel Andrés Messi Cuccittini": "Messi",
    "Ángel Fabián Di María Hernández": "Di María",
    "Kylian Mbappé Lottin": "Mbappé",
    "Julián Álvarez": "J. Álvarez",
    "Alexis Mac Allister": "Mac Allister",
    "Enzo Jeremías Fernández": "E. Fernández",
    "Rodrigo Javier De Paul": "De Paul",
    "Nicolás Hernán Gonzalo Otamendi": "Otamendi",
    "Nahuel Molina Lucero": "Molina",
    "Marcos Javier Acuña": "Acuña",
    "Cristian Gabriel Romero": "Romero",
    "Lautaro Javier Martínez": "Lautaro",
    "Antoine Griezmann": "Griezmann",
    "Ousmane Dembélé": "Dembélé",
    "Olivier Giroud": "Giroud",
    "Aurélien Tchouaméni": "Tchouaméni",
    "Adrien Rabiot": "Rabiot",
    "Theo Bernard François Hernández": "T. Hernández",
    "Randal Kolo Muani": "Kolo Muani",
    "Marcus Thuram": "Thuram",
    "Jules Koundé": "Koundé",
    "Dayot Upamecano": "Upamecano",
}


def short_name(full: str) -> str:
    if not isinstance(full, str):
        return "?"
    if full in _SHORT:
        return _SHORT[full]
    parts = full.split()
    return parts[-1] if parts else full


def sb_to_spadl_xy(x, y):
    """Map a StatsBomb (120x80) location to SPADL (105x68) coordinates.

    socceraction's convert_to_actions keeps x but flips y (StatsBomb y runs
    top->bottom, SPADL y runs bottom->top), so freeze-frame coordinates must be
    flipped the same way to line up with the SPADL action coordinates.
    """
    x = np.asarray(x, dtype=float) / SB_X * SP_X
    y = (SB_Y - np.asarray(y, dtype=float)) / SB_Y * SP_Y
    return x, y


def load_actions(loader, game, with_events=False):
    """Return SPADL actions (named) for one game row, optionally the raw events too."""
    events = loader.events(int(game.game_id), load_360=True)
    actions = spadl.statsbomb.convert_to_actions(events, int(game.home_team_id))
    actions = spadl.add_names(actions)
    if with_events:
        return actions, events
    return actions


# --------------------------------------------------------------------------- VAEP

_XFNS = [
    fs.actiontype_onehot,
    fs.bodypart_onehot,
    fs.result_onehot,
    fs.goalscore,
    fs.startlocation,
    fs.endlocation,
    fs.movement,
    fs.space_delta,
    fs.startpolar,
    fs.endpolar,
    fs.team,
    fs.time_delta,
]


def build_vaep(nb_prev_actions=3):
    return VAEP(nb_prev_actions=nb_prev_actions)


def fit_vaep(model, X, y, seed=42):
    """Fit VAEP reproducibly and quietly.

    socceraction's default fit uses an unseeded train/val split and verbose
    XGBoost; we fix the seed (split + trees, single-threaded) so the value
    surface -- and therefore every EV/Δ downstream -- is reproducible.
    """
    np.random.seed(seed)
    tree_params = {
        "n_estimators": 100, "max_depth": 3, "eval_metric": "auc",
        "early_stopping_rounds": 10, "enable_categorical": True,
        "random_state": seed, "n_jobs": 1,
    }
    return model.fit(X, y, tree_params=tree_params, fit_params={"verbose": False})


def vaep_features_labels(model, actions_by_game, home_team_by_game):
    """Compute concatenated features X and labels y over a list of (game_id, actions)."""
    X_list, y_list = [], []
    for gid, actions in actions_by_game:
        stub = _game_stub(gid, home_team_by_game[gid])
        X_list.append(model.compute_features(stub, actions))
        y_list.append(model.compute_labels(stub, actions))
    X = pd.concat(X_list).reset_index(drop=True)
    y = pd.concat(y_list).reset_index(drop=True)
    return X, y


class _game_stub:
    """compute_features/labels only need game_id and home_team_id; a tiny stand-in."""
    def __init__(self, gid, home_team_id=None):
        self.game_id = gid
        self.home_team_id = home_team_id


if __name__ == "__main__":
    # smoke test: train on a couple of games, rate the final
    loader = make_loader()
    games = loader.games(COMP_ID, SEASON_ID)
    grow = {int(r.game_id): r for _, r in games.iterrows()}
    train_ids = [3869519, 3869552]  # two semifinals
    model = build_vaep()

    home_by = {gid: int(grow[gid].home_team_id) for gid in train_ids + [FINAL_ID]}
    train_actions = [(gid, load_actions(loader, grow[gid])) for gid in train_ids]
    X, y = vaep_features_labels(model, train_actions, home_by)
    print("X", X.shape, "y", y.shape, "pos rate scores", round(y["scores"].mean(), 4))
    model.fit(X, y)
    print("fit ok")

    final_actions = load_actions(loader, grow[FINAL_ID])
    ratings = model.rate(_game_stub(FINAL_ID, home_by[FINAL_ID]), final_actions)
    print("ratings cols", list(ratings.columns))
    print(ratings["vaep_value"].describe().round(4).to_dict())
