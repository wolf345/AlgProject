#!/usr/bin/env python3
"""OpenVINO IR (person-attributes-recognition-crossroad-0230) -> ONNX.

只覆盖这份图里出现的算子：Const / Subtract / Convolution / Add / Multiply /
ReLU / Concat / MaxPool / ReduceMax / Sigmoid。均值 128 在图内 Subtract，
导出的 ONNX 输入仍是 0~255 BGR。
"""

import argparse
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


DTYPE = {
    "f32": (np.float32, TensorProto.FLOAT),
    "i64": (np.int64, TensorProto.INT64),
}


def parse_shape(text):
    return [int(x) for x in text.replace(" ", "").split(",") if x]


def ints(text):
    return [int(x) for x in text.split(",")]


def load_ir(xml_path, bin_path):
    root = ET.parse(xml_path).getroot()
    layers = {layer.get("id"): layer for layer in root.findall(".//layer")}
    incoming = {}
    for edge in root.findall(".//edge"):
        key = (edge.get("to-layer"), edge.get("to-port"))
        incoming[key] = (edge.get("from-layer"), edge.get("from-port"))
    weights = open(bin_path, "rb").read()
    return layers, incoming, weights


def const_array(layer, weights):
    data = layer.find("data")
    dtype_name = data.get("element_type")
    np_dtype, _ = DTYPE[dtype_name]
    offset = int(data.get("offset"))
    size = int(data.get("size"))
    shape = parse_shape(data.get("shape"))
    blob = weights[offset : offset + size]
    if len(blob) != size:
        raise RuntimeError("weight slice out of range: %s" % layer.get("name"))
    array = np.frombuffer(blob, dtype=np_dtype).reshape(shape).copy()
    return array


def output_ports(layer):
    node = layer.find("output")
    if node is None:
        return []
    return list(node.findall("port"))


def input_ports(layer):
    node = layer.find("input")
    if node is None:
        return []
    return list(node.findall("port"))


def tensor_of(layer_id, port_id):
    return "v%s_%s" % (layer_id, port_id)


def producer_name(layers, incoming, layer_id, port_id, rename):
    src_layer, src_port = incoming[(layer_id, port_id)]
    name = tensor_of(src_layer, src_port)
    return rename.get(name, name)


def convert(xml_path, bin_path, onnx_path):
    layers, incoming, weights = load_ir(xml_path, bin_path)
    initializers = []
    nodes = []
    rename = {}

    result_names = {
        "453": "attributes",
        "456": "top_color",
        "459": "bottom_color",
    }

    for layer_id, layer in layers.items():
        if layer.get("type") != "Const":
            continue
        port = output_ports(layer)[0]
        array = const_array(layer, weights)
        name = tensor_of(layer_id, port.get("id"))
        initializers.append(numpy_helper.from_array(array, name))

    # 只被 Result 消费的张量改成稳定输出名，方便后面认 blob。
    for layer_id, layer in layers.items():
        if layer.get("type") != "Result":
            continue
        src_layer, src_port = incoming[(layer_id, input_ports(layer)[0].get("id"))]
        key = tensor_of(src_layer, src_port)
        prefix = layer.get("name").split("/")[0]
        if prefix not in result_names:
            raise RuntimeError("unknown result %s" % layer.get("name"))
        rename[key] = result_names[prefix]

    graph_inputs = []
    for layer_id, layer in layers.items():
        kind = layer.get("type")
        if kind in ("Const", "Result"):
            continue
        if kind == "Parameter":
            port = output_ports(layer)[0]
            dims = [int(d.text) for d in port.findall("dim")]
            graph_inputs.append(helper.make_tensor_value_info("input", TensorProto.FLOAT, dims))
            rename[tensor_of(layer_id, port.get("id"))] = "input"
            continue

        inputs = []
        for port in input_ports(layer):
            inputs.append(producer_name(layers, incoming, layer_id, port.get("id"), rename))

        outs = []
        for port in output_ports(layer):
            # MaxPool 的索引输出没有下游，不导出。
            used = any(src[0] == layer_id and src[1] == port.get("id") for src in incoming.values())
            if not used:
                continue
            raw = tensor_of(layer_id, port.get("id"))
            outs.append(rename.get(raw, raw))
        if not outs:
            raise RuntimeError("layer %s has no used output" % layer.get("name"))

        data = layer.find("data")
        attrs = {}
        op = None
        if kind == "Convolution":
            op = "Conv"
            in_shape = [int(d.text) for d in input_ports(layer)[0].findall("dim")]
            weight = None
            src_layer = incoming[(layer_id, input_ports(layer)[1].get("id"))][0]
            weight = const_array(layers[src_layer], weights)
            in_c = in_shape[1]
            group = in_c // int(weight.shape[1])
            if in_c % int(weight.shape[1]) != 0:
                raise RuntimeError("bad conv group on %s" % layer.get("name"))
            pads_begin = ints(data.get("pads_begin"))
            pads_end = ints(data.get("pads_end"))
            attrs = {
                "strides": ints(data.get("strides")),
                "dilations": ints(data.get("dilations")),
                "pads": [pads_begin[0], pads_begin[1], pads_end[0], pads_end[1]],
                "group": int(group),
            }
        elif kind == "Add":
            op = "Add"
        elif kind == "Subtract":
            op = "Sub"
        elif kind == "Multiply":
            op = "Mul"
        elif kind == "ReLU":
            op = "Relu"
        elif kind == "Concat":
            op = "Concat"
            attrs = {"axis": int(data.get("axis"))}
        elif kind == "Sigmoid":
            op = "Sigmoid"
        elif kind == "MaxPool":
            op = "MaxPool"
            pads_begin = ints(data.get("pads_begin"))
            pads_end = ints(data.get("pads_end"))
            attrs = {
                "kernel_shape": ints(data.get("kernel")),
                "strides": ints(data.get("strides")),
                "dilations": ints(data.get("dilations")),
                "pads": [pads_begin[0], pads_begin[1], pads_end[0], pads_end[1]],
                "ceil_mode": 0 if data.get("rounding_type") == "floor" else 1,
            }
        elif kind == "ReduceMax":
            op = "ReduceMax"
            axes_layer = incoming[(layer_id, input_ports(layer)[1].get("id"))][0]
            axes = const_array(layers[axes_layer], weights).astype(np.int64).reshape(-1)
            attrs = {"axes": axes.tolist(), "keepdims": 1 if data.get("keep_dims") == "true" else 0}
            inputs = inputs[:1]
        else:
            raise RuntimeError("unsupported layer %s %s" % (kind, layer.get("name")))

        nodes.append(helper.make_node(op, inputs, outs, name=layer.get("name").replace("/", "_"), **attrs))

    outputs = [
        helper.make_tensor_value_info("attributes", TensorProto.FLOAT, [1, 8, 1, 1]),
        helper.make_tensor_value_info("top_color", TensorProto.FLOAT, [1, 2, 1, 1]),
        helper.make_tensor_value_info("bottom_color", TensorProto.FLOAT, [1, 2, 1, 1]),
    ]
    graph = helper.make_graph(nodes, "person_attr_crossroad_0230", graph_inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    print("wrote", onnx_path, "nodes", len(nodes), "initializers", len(initializers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", required=True)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--onnx", required=True)
    args = parser.parse_args()
    convert(args.xml, args.bin, args.onnx)


if __name__ == "__main__":
    main()
