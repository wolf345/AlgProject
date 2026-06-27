#!/usr/bin/env python3
"""对比 yolo26m-reid ONNX 与 ncnn 输出是否一致。"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np


def load_onnx(path):
    import onnxruntime as ort

    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def run_onnx(session, bgr):
    resized = cv2.resize(bgr, (448, 448))
    x = resized.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return session.run(None, {"images": x})[0][0]


def run_ncnn(param, bin_path, bgr):
    import ncnn

    resized = cv2.resize(bgr, (448, 448))
    mat = ncnn.Mat.from_pixels(resized.data, ncnn.Mat.PixelType.PIXEL_BGR, 448, 448)
    mean = [0.0, 0.0, 0.0]
    norm = [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0]
    mat.substract_mean_normalize(mean, norm)

    net = ncnn.Net()
    net.load_param(param)
    net.load_model(bin_path)
    ex = net.create_extractor()
    ex.input("in0", mat)
    _, out0 = ex.extract("out0")
    feat = np.array(out0).reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    if norm > 1e-12:
        feat /= norm
    return feat


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default=os.path.join(root, "models/reid/yolo26m-reid.onnx"))
    parser.add_argument("--param", default=os.path.join(root, "models/reid/yolo26m-reid-opt.param"))
    parser.add_argument("--bin", default=os.path.join(root, "models/reid/yolo26m-reid-opt.bin"))
    parser.add_argument("--image", default="")
    args = parser.parse_args()

    if not args.image:
        imgs = glob.glob(os.path.join(root, "demo_dataset/**/*.jpg"), recursive=True)
        if not imgs:
            print("no test image", file=sys.stderr)
            return 1
        args.image = imgs[0]

    bgr = cv2.imread(args.image)
    if bgr is None:
        print("failed to read", args.image, file=sys.stderr)
        return 1

    onnx_out = run_onnx(load_onnx(args.onnx), bgr)
    ncnn_out = run_ncnn(args.param, args.bin, bgr)

    cos = float(np.dot(onnx_out, ncnn_out))
    diff = float(np.max(np.abs(onnx_out - ncnn_out)))
    print("image:", args.image)
    print("onnx norm:", float(np.linalg.norm(onnx_out)))
    print("ncnn norm:", float(np.linalg.norm(ncnn_out)))
    print("cosine:", cos)
    print("max abs diff:", diff)
    return 0 if cos > 0.99 else 1


if __name__ == "__main__":
    raise SystemExit(main())
