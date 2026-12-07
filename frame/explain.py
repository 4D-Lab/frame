import os
import uuid
import argparse
from pathlib import Path

import torch
import joblib
from tqdm import tqdm
from torch_geometric.explain import (Explainer,
                                     CaptumExplainer,
                                     GNNExplainer)
from torch_geometric.loader import DataLoader

from frame.source import explain, models, utils
from frame.source.explain import aggregate
from frame.source.explain import pharmacophores

device = "cuda" if torch.cuda.is_available() else "cpu"

ALGORITHMS = ("ig", "gnnex")
BASELINES = ("native", "aggregated")


def _parse_args():
    """Parse ``frame_explain`` command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", dest="config", required=True)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="ig",
                        help="Attribution algorithm to use.")
    parser.add_argument("--baseline", choices=BASELINES, default="native",
                        help="`native` explains the loader in metadata; "
                             "`aggregated` runs the atom-level model and "
                             "aggregates attributions per BRICS fragment.")
    parser.add_argument("--pharmacophore", default=None,
                        choices=list(pharmacophores.CLASSIFIERS),
                        help="Case study for fragment hit rate.")
    parser.add_argument("--gnnex-epochs", type=int, default=100,
                        help="Epochs for GNNExplainer mask optimisation.")
    return parser.parse_args()


def _resolve_name(config: dict):
    name = config.get("name", "none")
    if name.lower() == "none":
        name = str(uuid.uuid4()).split("-")[0]
        config["name"] = name
    return name


def _build_algorithm(algorithm: str, epochs: int):
    if algorithm == "ig":
        return CaptumExplainer("IntegratedGradients")
    return GNNExplainer(epochs=epochs)


def _explainer_mode(algorithm: str, task: str):
    """Return the PyG model mode for an algorithm and task.

    The classifier has a single logit output. GNNExplainer must use
    binary mode, because cross-entropy over one column is always zero
    and would leave its masks without a gradient. Integrated Gradients
    keeps the multiclass mode, which attributes that same logit.
    """
    if task != "classification":
        return "regression"
    if algorithm == "gnnex":
        return "binary_classification"
    return "multiclass_classification"


def _build_explainer(model, algorithm: str, task: str, epochs: int):
    mode = _explainer_mode(algorithm, task)
    return Explainer(model=model,
                     algorithm=_build_algorithm(algorithm, epochs),
                     explanation_type="model",
                     edge_mask_type="object",
                     node_mask_type="attributes",
                     model_config=dict(mode=mode,
                                       task_level="graph",
                                       return_type="raw"))


def _load_artefacts(config: dict, joblib_key: str, checkpoint_key: str):
    """Load a dataset joblib + trained checkpoint by config key.

    Args:
        config: params["Data"] block.
        joblib_key: Key into config pointing to the dataset joblib.
        checkpoint_key: Key into config pointing to the model
            checkpoint.

    Returns:
        Dict with keys dataset, metadata, state_dict.

    Raises:
        KeyError: If either key is missing.
        FileNotFoundError: If either path does not exist.
    """
    joblib_path = Path(config[joblib_key])
    ckpt_path = Path(config[checkpoint_key])
    data = joblib.load(joblib_path)
    state = torch.load(ckpt_path, map_location=device)
    return {"dataset": data["dataset"],
            "metadata": data["metadata"],
            "state_dict": state}


def _model_config(tune: dict, metadata: dict, task: str, params: dict):
    """Merge the fixed tune config with dataset metadata for model init."""
    cfg = dict(tune)
    cfg["feat_size"] = metadata["feat_size"]
    cfg["edge_dim"] = metadata["edge_dim"]
    cfg["bce_weight"] = metadata["bce_weight"]
    cfg["deg"] = metadata.get("deg")
    cfg["task"] = task
    cfg["regression_loss"] = params["Data"].get("regression_loss", "mse")
    return cfg


def _read_predictions(task: str, model_out):
    """Return (logit_list, pred, pred_lbl) for a forward pass."""
    if task == "classification":
        logit = model_out.cpu().detach()
        logit_list = list(torch.ravel(logit).numpy())
        detach = torch.sigmoid(logit)
        pred = list(torch.ravel(detach).numpy())
        pred_lbl = (detach >= 0.5).int()
    else:
        detach = model_out.cpu().detach()
        pred = list(torch.ravel(detach).numpy())
        logit_list = pred
        pred_lbl = [None] * detach.shape[0]
    return logit_list, pred, pred_lbl


def _run_native(model, dataloader, explainer, task: str,
                mol_exp: explain.MolExplain):
    """Iterate batches, run explainer, hand off to MolExplain."""
    for batch in tqdm(dataloader, ncols=120, desc="Explaining"):
        batch.to(device)
        model_out = model(x=batch.x.float(),
                          edge_index=batch.edge_index,
                          edge_attr=batch.edge_attr.float(),
                          batch=batch.batch)
        logit_list, pred, pred_lbl = _read_predictions(task, model_out)
        explanation = explainer(batch.x.float(), batch.edge_index,
                                edge_attr=batch.edge_attr.float(),
                                batch=batch.batch)
        mol_exp.process_batch(explanation, logit_list, pred, pred_lbl,
                              batch.to_data_list())


def _run_aggregated(model, dataloader, explainer, task: str,
                    smiles_index: dict, mol_exp: explain.MolExplain):
    """Aggregate atom-level attributions into fragment-level scores."""
    for batch in tqdm(dataloader, ncols=120, desc="Aggregating"):
        batch.to(device)
        model_out = model(x=batch.x.float(),
                          edge_index=batch.edge_index,
                          edge_attr=batch.edge_attr.float(),
                          batch=batch.batch)
        logit_list, pred, pred_lbl = _read_predictions(task, model_out)
        explanation = explainer(batch.x.float(), batch.edge_index,
                                edge_attr=batch.edge_attr.float(),
                                batch=batch.batch)
        graphs = batch.to_data_list()
        for graph in graphs:
            record = smiles_index.get(getattr(graph, "smiles", None))
            if record is not None:
                graph.agg_atom_map = dict(enumerate(
                    record["atom_to_fragment"]))
        agg = aggregate.aggregated_batch_masks(explanation.node_mask,
                                               explanation.batch,
                                               graphs, smiles_index)
        mol_exp.process_aggregated_batch(agg, logit_list, pred,
                                         pred_lbl, graphs)


def _validate_options(algorithm: str, baseline: str,
                      pharmacophore: str):
    """Raise ValueError on unknown explain options."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}, "
                         f"got {algorithm!r}")
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}, "
                         f"got {baseline!r}")
    if (pharmacophore is not None
            and pharmacophore not in pharmacophores.CLASSIFIERS):
        raise ValueError("pharmacophore must be one of "
                         f"{list(pharmacophores.CLASSIFIERS)}, "
                         f"got {pharmacophore!r}")


def main(config, algorithm: str = "ig", baseline: str = "native",
         pharmacophore: str = None, gnnex_epochs: int = 100):
    """Compute fragment/atom attributions for a trained model.

    Args:
        config: Path to a YAML parameters file, or a parameters dict
            (e.g. built in a notebook).
        algorithm: Attribution algorithm, ``"ig"`` or ``"gnnex"``.
            Defaults to ``"ig"``.
        baseline: ``"native"`` explains the loader in metadata;
            ``"aggregated"`` runs the atom-level model and aggregates
            attributions per BRICS fragment. Defaults to ``"native"``.
        pharmacophore: Case study for fragment hit rate, or None to
            skip it. Defaults to None.
        gnnex_epochs: Epochs for GNNExplainer mask optimisation.
            Defaults to 100.

    Raises:
        ValueError: If an option is unknown, or the aggregated baseline
            is requested without an atom-level dataset and
            ``Data.path_joblib_frag``.
    """
    _validate_options(algorithm, baseline, pharmacophore)
    params = utils.load_params(config)

    data_cfg = params["Data"]
    name = _resolve_name(data_cfg)
    cwd = Path(os.getcwd())
    out_root = cwd / "output" / name / "explain" / algorithm
    out_dir = out_root / baseline
    os.makedirs(out_dir, exist_ok=True)

    tune = models.tune_fixed(params)
    task = data_cfg.get("task", "classification").lower()
    batch_size = int(data_cfg.get("batch_size", 64))
    model_name = data_cfg.get("model", "gat").lower()

    primary = _load_artefacts(data_cfg, "path_joblib", "path_checkpoint")
    cfg = _model_config(tune, primary["metadata"], task, params)
    model = models.select_model(model_name, cfg)
    model.load_state_dict(primary["state_dict"])
    model.eval()

    explainer = _build_explainer(model, algorithm, task,
                                 gnnex_epochs)
    dataset = primary["dataset"]
    loader = primary["metadata"]["loader"]
    dataloader = DataLoader(dataset, batch_size=batch_size,
                            num_workers=4,
                            persistent_workers=True)

    if baseline == "aggregated":
        if loader != "default":
            raise ValueError("aggregated baseline requires path_joblib to "
                             "point at the atom-level dataset (loader="
                             "default); got loader=" + loader)
        frag_path = data_cfg.get("path_joblib_frag")
        if frag_path is None:
            raise ValueError("aggregated baseline requires "
                             "Data.path_joblib_frag in the config.")
        frag_data = joblib.load(Path(frag_path))
        smiles_index = aggregate.build_smiles_index(frag_data["dataset"])
        mol_exp = explain.MolExplain("decompose", out_dir,
                                     algorithm=algorithm)
        _run_aggregated(model, dataloader, explainer, task,
                        smiles_index, mol_exp)
    else:
        mol_exp = explain.MolExplain(loader, out_dir, algorithm)
        _run_native(model, dataloader, explainer, task, mol_exp)

    classifier = None
    class_names = None
    if pharmacophore is not None:
        classifier = pharmacophores.get_classifier(pharmacophore)
        class_names = pharmacophores.get_class_names(pharmacophore)
    mol_exp.finalize(classifier=classifier, class_names=class_names)

    # Cross-explainer Spearman: if the *other* algorithm has already
    # produced records under the same baseline directory, write a
    # summary JSON next to this run.
    other = "gnnex" if algorithm == "ig" else "ig"
    other_dir = cwd / "output" / name / "explain" / other / baseline
    other_records = other_dir / "records.npz"
    if other_records.exists():
        peer = _load_records_npz(other_records)
        spearman_path = out_dir / "cross_explainer_spearman.json"
        other_path = other_dir / "cross_explainer_spearman.json"
        explain.spearman_between_runs(mol_exp.records, peer, spearman_path)
        explain.spearman_between_runs(peer, mol_exp.records, other_path)
    _dump_records_npz(mol_exp.records, out_dir / "records.npz")


def _dump_records_npz(records, path):
    """Persist accumulated per-molecule scores for later Spearman pairing.

    Stores SMILES, fragments, and the 1-D scores vector per molecule in a
    single .npz archive (one entry per molecule, plus a manifest list of
    SMILES). This is the minimum needed to recompute cross-explainer
    Spearman after the fact, without redoing the attribution run.
    """
    import numpy as np
    smiles = [r["smiles"] for r in records]
    payload = {"smiles": np.array(smiles, dtype=object)}
    for i, r in enumerate(records):
        payload[f"scores_{i}"] = np.asarray(r["scores"], dtype=float)
        payload[f"frags_{i}"] = np.array(r["fragments"], dtype=object)
        payload[f"top_{i}"] = np.array(
            "" if r["top_fragment"] is None else r["top_fragment"],
            dtype=object)
    np.savez(path, **payload)


def _load_records_npz(path):
    """Load records saved by `_dump_records_npz`."""
    import numpy as np
    arch = np.load(path, allow_pickle=True)
    smiles = list(arch["smiles"])
    records = []
    for i, smi in enumerate(smiles):
        records.append({"smiles": str(smi),
                        "scores": arch[f"scores_{i}"],
                        "fragments": list(arch[f"frags_{i}"]),
                        "top_fragment": (str(arch[f"top_{i}"])
                                         if str(arch[f"top_{i}"]) != ""
                                         else None)})
    return records


def cli():
    """Command-line entry point for ``frame_explain``."""
    args = _parse_args()

    main(args.config, algorithm=args.algorithm, baseline=args.baseline,
         pharmacophore=args.pharmacophore, gnnex_epochs=args.gnnex_epochs)
