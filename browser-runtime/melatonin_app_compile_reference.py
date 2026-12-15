"""Native drowse composing the app check's steering over a hosted core pack.

    python browser-runtime/melatonin_app_compile_reference.py --repo MODEL_DIR --core CORE_PACK_DIR \
        --context 2048 --fingerprint PACK_MODEL_FINGERPRINT --out OUT.json [--chat] EXPR...

The app (webui/scripts/melatonin-app-check.mjs --compile) composes each expression with the
browser's core-pack compiler; this script composes the same expressions with native drowse over
the same inputs, so the two Program JSON documents can be compared:

* the core pack's manifold archives for the context are extracted into a scratch DROWSE_HOME (their
  fitted pairs are the ones the browser reads);
* the pack's neutral whitener (low-rank factors) becomes native's resident whitener and neutral
  means exactly as drowse-core's ``Whitener::from_low_rank`` builds it (pseudo rows
  ``sqrt(rank * eigenvalue) * basis`` in fp32, the pack's ridge);
* the model is the ``mlc_q4_torch`` fp32 oracle over the same q4 weights, its loaded-weights
  fingerprint set to ``--fingerprint``, the ``model_fingerprint`` the pack's fits record (the
  variant's ``modelIdentitySha256`` for a fit the current browser fitter or pack builder made; the
  lock's legacy runtime identity for one MLC made).

Why the fingerprint is overridden and nothing else: a fit's capture identity is drowse-core's
(capture version 4), the render of its rows (each row's token ids and pool index, in the fit's
node partition) bound to the ``model_fingerprint`` it records, so a browser fit and a native one
over the same corpus and tokenizer differ only in that fingerprint. The browser records its model
identity (it runs the q4 or f16 weights the catalog lists); native records the loaded weights'
fingerprint (``loaded_model_fingerprint``), which differs for any weights, the oracle's included.
That difference is real, and it is the one thing this script papers over: with the oracle
claiming the pack's fingerprint, native's own load check (``CaptureIdentity.matches``) recomputes
the capture from the extracted corpus and the tokenizer and accepts each fit as current, or
refuses it ("capture inputs changed"), which a case then records as its error. A fit the browser
wrote before version 4 records the browser's old digests, which native cannot reproduce: such a
pack is refused here until it is refit.

Each expression is then composed (``session.steering``) and, unless ``--no-decode``, decoded
greedily on the oracle, beside one unsteered decode. Nothing here writes outside --home.

``--measure`` records what each decode measured, as the app check's ``--envelopes`` does: every
token's ``scope: "token"`` measurement envelope (native's live geometry, through a live-scores
token consumer) and the reply's ``scope: "aggregate"`` one, for the probes ``--probe`` attached
(repeatable). ``--manifold`` loads a fitted archive beside the pack's (an app-fitted curved one,
say); native takes one model fingerprint, so its fits and the pack's are read in separate runs.
``--accept-recorded-captures`` loads fits whose recorded capture identity native
cannot reproduce (a pack fitted before capture version 4) as current: measurement parity reads the
fitted geometry, which the capture identity does not change, so only use it for that.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import sys
import time
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--repo", type=pathlib.Path, required=True)
parser.add_argument("--core", type=pathlib.Path, required=True)
parser.add_argument("--context", type=int, required=True)
parser.add_argument("--fingerprint", required=True)
parser.add_argument("--home", type=pathlib.Path, required=True)
parser.add_argument("--out", type=pathlib.Path, required=True)
parser.add_argument("--chat", action="store_true")
parser.add_argument("--prompt", default="Write one sentence about the sea.")
parser.add_argument("--max-tokens", type=int, default=24)
parser.add_argument("--probe", action="append", default=[], help="SELECTOR:NAME attached before composing (repeatable)")
parser.add_argument("--measure", action="store_true", help="record each decode's measurement envelopes")
parser.add_argument("--manifold", action="append", type=pathlib.Path, default=[],
                    help="a fitted .drowse archive (the app check's --fit output) loaded beside the pack's, as local/NAME")
parser.add_argument("--accept-recorded-captures", action="store_true",
                    help="treat every fit's recorded capture identity as current (measurement parity only)")
parser.add_argument("--no-decode", action="store_true")
parser.add_argument("expressions", nargs="*")
args = parser.parse_args()

args.home.mkdir(parents=True, exist_ok=True)
os.environ["DROWSE_HOME"] = str(args.home.resolve())
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

import mlc_q4_torch  # noqa: E402
from drowse import _core  # noqa: E402
from drowse.generation.sampling import SamplingConfig  # noqa: E402
from drowse.geometry.whitener import LayerWhitener  # noqa: E402
from drowse.model import fingerprint as fingerprint_module  # noqa: E402
from drowse.session.neutral import NeutralBaseline  # noqa: E402
from drowse.session.session import DrowseSession  # noqa: E402
from drowse.store.bundled import materialize_bundled_artifacts  # noqa: E402

# The pack's manifolds, over whatever the bundle materialized under the same names.
materialize_bundled_artifacts()
model_ids = set()
for archive in sorted((args.core / "manifolds" / str(args.context)).glob("*.drowse")):
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if not name.startswith("manifolds/"):
                continue
            target = args.home / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(name))
            stem = pathlib.PurePosixPath(name).stem
            if name.endswith(".safetensors") and stem.startswith("_z"):
                encoded = stem[2:]
                model_ids.add(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode())
for archive in args.manifold:
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if name.startswith("manifolds/"):
                target = args.home / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bundle.read(name))
if len(model_ids) != 1:
    raise SystemExit(f"the pack's fits name {sorted(model_ids)}, not one model")
model_id = model_ids.pop()

# The pack's whitener, as drowse-core's from_low_rank builds it.
sidecar = json.loads((args.core / str(args.context) / "neutral-whitener.json").read_text())
tensors = load_file(args.core / str(args.context) / "neutral-whitener.safetensors")
centered, ridge, means = {}, {}, {}
for layer in sidecar["layer_map"]:
    eigenvalues = tensors[f"layer_{layer}.eigenvalues"].astype(np.float64)
    basis = tensors[f"layer_{layer}.basis"].astype(np.float64)
    if basis.shape[0] != eigenvalues.shape[0]:
        basis = basis.T
    centered[layer] = (np.sqrt(eigenvalues.shape[0] * eigenvalues)[:, None] * basis).astype(np.float32)
    ridge[layer] = float(sidecar["ridge_per_layer"][str(layer)])
    means[layer] = tensors[f"layer_{layer}.mean"].astype(np.float32).reshape(-1)
whitener = LayerWhitener(_core.Whitener.from_factors(centered, ridge, means))
neutral_means = {layer: torch.from_numpy(mean.copy()) for layer, mean in means.items()}

started = time.time()
model = mlc_q4_torch.build_transformers_model(args.repo).float().eval()
for parent in list(model.modules()):
    for child_name, child in list(parent.named_children()):
        if isinstance(child, mlc_q4_torch.MlcLinear) and child.output_dtype is None:
            linear = torch.nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=child.bias is not None)
            linear.weight, linear.bias = child.weight, child.bias
            setattr(parent, child_name, linear)
model.config._name_or_path = model_id
base = getattr(model, "_orig_mod", model)
fingerprint_module._MODEL_FINGERPRINT_CACHE[base] = (
    fingerprint_module._model_state_signature(base), model_id, args.fingerprint,
)
from transformers import AutoTokenizer  # noqa: E402

tokenizer = AutoTokenizer.from_pretrained(str(args.repo))
session = DrowseSession(model, tokenizer, probes=[])


# The pack's neutral unit statistics (neuron and head means and scales), as native's UnitStats.
from drowse.units.stats import LayerUnitStats, UnitStats  # noqa: E402

statistics_sidecar = json.loads((args.core / "neutral-statistics.json").read_text())
statistics = load_file(args.core / statistics_sidecar["tensor_file"])
n_layers = int(statistics_sidecar["model_layer_count"])
head_shape = statistics_sidecar["shapes"]["head_mean"]  # [layers, heads, head_dim]
unit_stats = UnitStats(
    layers={
        layer: LayerUnitStats(
            neuron_mean=torch.from_numpy(statistics["neuron_mean"].reshape(n_layers, -1)[layer].copy()),
            neuron_scale=torch.from_numpy(statistics["neuron_scale"].reshape(n_layers, 2, -1)[layer].copy()),
            head_mean=torch.from_numpy(statistics["head_mean"].reshape(head_shape)[layer].copy()),
            head_scale=torch.from_numpy(statistics["head_scale"].reshape(n_layers, -1)[layer].copy()),
        )
        for layer in range(n_layers)
    },
    n_documents=int(statistics_sidecar["n_documents"]),
)

report = {}


class PackNeutral(NeutralBaseline):
    """The pack's whitener and means in place of a neutral capture."""

    def ensure(self, *_args, **_kwargs):
        return None

    def require_means(self):
        return neutral_means

    @property
    def means(self):
        return neutral_means

    @property
    def resident_whitener(self):
        return whitener


    def whitener(self, *_args, **_kwargs):
        return whitener

    @property
    def unit_stats(self):
        return unit_stats

    @property
    def units_unavailable(self):
        return None


session._neutral.__class__ = PackNeutral
# The geometry instrument took the neutral's bound `whitener` at construction.
session._geometry_instrument._ensure_whitener = lambda: whitener
session._geometry_instrument.adopt_whitener(whitener)

# The pack's fits load through native's own capture check (see the module docstring): each
# extracted fit's recorded capture identity beside the one native computes for it.
from drowse.fit.pipeline import prepare_manifold_capture_identity  # noqa: E402
from drowse.store.manifold_folder import ManifoldFolder  # noqa: E402

report["captures"] = {}
for pair in sorted((args.home / "manifolds").glob("*/*/_z*.json")):
    recorded = json.loads(pair.read_text())
    if recorded.get("model_fingerprint") != args.fingerprint:
        continue
    native = prepare_manifold_capture_identity(
        session._registry._binding, ManifoldFolder.load(pair.parent), args.fingerprint,
    )
    report["captures"][f"{pair.parent.parent.name}/{pair.parent.name}"] = {
        "capture_version": recorded.get("capture_version"),
        "recorded": {key: recorded.get(key) for key in (
            "capture_render_sha256", "capture_sha256", "baseline_prompts_sha256")},
        "native": {
            "capture_render_sha256": native.capture_render_sha256,
            "capture_sha256": native.capture_sha256,
            "baseline_prompts_sha256": native.baseline_prompts_sha256,
        },
        "current": native.matches(recorded.get("capture_version"), recorded.get("capture_sha256")),
    }
report |= {"model_id": model_id, "fingerprint": args.fingerprint, "build_s": round(time.time() - started, 1), "cases": []}
if args.accept_recorded_captures:
    from drowse.fit.pipeline import CaptureIdentity  # noqa: E402

    CaptureIdentity.matches = lambda _self, _version, _digest: True
report["probes"] = {}
for item in args.probe:
    selector, name = item.split(":")
    report["probes"][name] = session._roster.attach(selector, as_name=name)


def decode():
    """Greedy tokens, text, and each step's top-20 (id, logprob) from the model's own logits
    (drowse reports a greedy token's logprob under the one-token support, 0), so a divergence from
    the app can be told apart as a near tie or not."""
    sampling = SamplingConfig(temperature=0, max_tokens=args.max_tokens)
    kwargs = {"raw": not args.chat, "stateless": True, "sampling": sampling}
    if args.chat:
        kwargs["thinking"] = False
    steps = []
    events = []
    if args.measure:
        from drowse.generation.token_callback import TokenConsumer, TokenConsumerOptions

        kwargs["on_token"] = TokenConsumer(
            lambda event: events.append({
                "raw_index": event.raw_index, "token_id": event.token_id, "measurements": event.measurements,
            }),
            TokenConsumerOptions(live_scores=True),
        )

    def top(_module, _args, _kwargs, out):
        logprobs = torch.log_softmax(out.logits[0, -1].detach().float(), dim=-1)
        values, ids = logprobs.topk(20)
        steps.append([[int(i), round(float(v), 4)] for i, v in zip(ids, values)])

    handle = model.register_forward_hook(top, with_kwargs=True)
    try:
        result = session.generate(args.prompt, **kwargs)
    finally:
        handle.remove()
    measured = {"envelopes": events, "aggregate": result.first.measurements} if args.measure else {}
    return [int(t) for t in result.first.tokens], result.first.text, steps, measured


if not args.no_decode:
    tokens, text, steps, measured = decode()
    report["unsteered"] = {"tokens": tokens, "text": text, "steps": steps, **measured}
for expression in args.expressions:
    case = {"expr": expression}
    try:
        with session.steering(expression):
            program = session._steering.plan.program
            case["program_json"] = None if program is None else program.to_json()
            if not args.no_decode:
                case["tokens"], case["text"], case["steps"], measured = decode()
                case |= measured
    except Exception as error:  # noqa: BLE001 - recorded per case
        case["error"] = f"{type(error).__name__}: {error}"[:600]
    report["cases"].append(case)
    print(json.dumps({key: value for key, value in case.items() if key not in ("program_json", "steps", "envelopes", "aggregate")})[:400], flush=True)
# Whether native kept each --manifold archive's fit or refit it (a corpus digest it did not
# reproduce reads as stale, and an attach refits): its tensors as loaded beside the archive's.
report["manifolds"] = {}
for archive in args.manifold:
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            if name.startswith("manifolds/") and name.endswith(".safetensors"):
                kept = (args.home / name).read_bytes() == bundle.read(name)
                report["manifolds"][name] = {"kept": kept}
                print(f"{name}: {'kept' if kept else 'REFIT by native'}", flush=True)
args.out.write_text(json.dumps(report, indent=1, default=str))
