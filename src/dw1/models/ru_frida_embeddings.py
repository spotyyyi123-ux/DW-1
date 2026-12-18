"""Use intermediate Mini-FRIDA tensors as frozen Russian text features."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dw1.models.ru_detector import RussianDetector

OUTPUTS = ("logits", "select", "dw1_final_mean", "dw1_middle_mean")


class FridaEmbeddings:
    def __init__(self, directory: Path):
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper

        self.detector = RussianDetector(directory)
        self.manifest = self.detector.manifest
        # RussianDetector checks the pinned model revision and the downloaded file hashes.
        model = onnx.load(directory / "model.onnx", load_external_data=False)
        graph = model.graph
        tensors = {name for node in graph.node for name in node.output}
        if not {"select", "layer_norm_14", "layer_norm_8"} <= tensors:
            raise ValueError("Pinned Mini-FRIDA embedding tensors are missing")
        graph.initializer.extend([
            helper.make_tensor("dw1_dim_token", TensorProto.INT64, [1], [1]),
            helper.make_tensor("dw1_dim_hidden", TensorProto.INT64, [1], [2]),
        ])
        graph.node.extend([
            helper.make_node("Cast", ["attention_mask"], ["dw1_mask"], to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["dw1_mask", "dw1_dim_hidden"], ["dw1_mask3"]),
            helper.make_node("ReduceSum", ["dw1_mask3", "dw1_dim_token"], ["dw1_count"],
                             keepdims=0),
        ])
        pooled = (("layer_norm_14", "dw1_final_mean"), ("layer_norm_8", "dw1_middle_mean"))
        for layer, name in pooled:
            graph.node.extend([
                helper.make_node("Mul", [layer, "dw1_mask3"], [name + "_masked"]),
                helper.make_node("ReduceSum", [name + "_masked", "dw1_dim_token"],
                                 [name + "_sum"], keepdims=0),
                helper.make_node("Div", [name + "_sum", "dw1_count"], [name]),
            ])
        graph.output.extend([
            helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 312])
            for name in OUTPUTS[1:]
        ])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"],
        )

    def features(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = self.detector.tokenizer.encode_batch([self.detector.normalize(t) for t in texts])
        source = {
            "input_ids": np.asarray([row.ids for row in enc], dtype=np.int64),
            "attention_mask": np.asarray([row.attention_mask for row in enc], dtype=np.int64),
        }
        logits, *hidden = self.session.run(list(OUTPUTS), source)
        logits = np.asarray(logits, dtype=np.float64)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return np.concatenate(hidden, axis=1), exp[:, 1] / exp.sum(axis=1)
