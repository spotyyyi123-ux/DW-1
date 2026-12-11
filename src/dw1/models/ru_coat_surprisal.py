"""CPU-only next-token statistics from a pinned Russian causal ONNX model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import logsumexp

MAX_TOKENS = 64
POSITION_STEP = 3
OUTPUT_SIZE = 30


def describe_logits(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Summarize probability, rank and entropy for observed continuation tokens."""
    if not targets.size:
        return np.zeros(OUTPUT_SIZE, dtype=np.float32)
    observed = logits[np.arange(len(targets)), targets]
    log_z = logsumexp(logits, axis=-1)
    surprisal = log_z - observed
    log_rank = np.log1p(np.sum(logits > observed[:, None], axis=-1))
    entropy = log_z - np.einsum("ij,ij->i", np.exp(logits - log_z[:, None]), logits)
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    return np.asarray([
        *(
            item for values in (surprisal, log_rank, entropy, surprisal - entropy)
            for item in (values.mean(), values.std(), *np.quantile(values, quantiles))
        ),
        np.mean(log_rank == 0),
        np.mean(log_rank <= np.log(10)),
    ], dtype=np.float32)


class CausalSurprisal:
    def __init__(self, path: Path, threads: int = 5):
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        model = onnx.load(path / "onnx/model_quantized.onnx")
        graph = model.graph
        head = graph.node[-1]
        if head.op_type != "MatMul" or list(head.output) != ["logits"]:
            raise ValueError("Unexpected causal model projection")
        graph.input.append(helper.make_tensor_value_info(
            "sample_positions", TensorProto.INT64, [None],
        ))
        graph.node.insert(len(graph.node) - 1, helper.make_node(
            "Gather", [head.input[0], "sample_positions"], ["sampled_hidden"], axis=1,
        ))
        graph.node[-1].input[0] = "sampled_hidden"
        self.session = ort.InferenceSession(
            model.SerializeToString(), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = self.session.get_inputs()
        self.empty_past = {
            entry.name: (int(entry.shape[1]), int(entry.shape[3]))
            for entry in self.inputs if entry.name.startswith("past_key_values.")
        }

    def features(self, texts: list[str], stage: str | None = None) -> np.ndarray:
        sequences = [encoded.ids for encoded in self.tokenizer.encode_batch(texts)]
        scores = np.zeros((len(texts), OUTPUT_SIZE), dtype=np.float32)
        order = sorted((i for i in range(len(texts)) if len(sequences[i]) > 1),
                       key=lambda i: len(sequences[i]))
        for start in range(0, len(order), 6):
            batch = order[start:start + 6]
            length = max(len(sequences[i]) for i in batch)
            ids = np.zeros((len(batch), length), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(batch):
                seq = sequences[i]
                ids[row, :len(seq)] = seq
                mask[row, :len(seq)] = 1
            sample_positions = np.arange(0, length - 1, POSITION_STEP, dtype=np.int64)
            positions = np.broadcast_to(np.arange(length, dtype=np.int64), ids.shape).copy()
            feeds = {
                "input_ids": ids,
                "attention_mask": mask,
                "position_ids": positions,
                "sample_positions": sample_positions,
                **{name: np.zeros((len(batch), heads, 0, dim), np.float32)
                   for name, (heads, dim) in self.empty_past.items()},
            }
            logits, = self.session.run(["logits"], feeds)
            for row, i in enumerate(batch):
                n = len(sequences[i])
                targets = ids[row, 1:n:POSITION_STEP]
                scores[i] = describe_logits(logits[row, :len(targets)], targets)
            if stage and start % 600 == 0:
                print(f"{stage} causal scores: {start + len(batch)}/{len(order)}", flush=True)
        return scores
