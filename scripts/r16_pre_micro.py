# -*- coding: utf-8 -*-
"""R14 · T3 根因微基准（板端）：letterbox 各组件耗时拆分，解释 DVPP drop-in 无增益。

组件：cv_resize / cv_full(letterbox) / dvpp_full / h2d(pack+memcpy) /
vpc_resize(async+sync) / d2h / paste_norm(canvas+cvtColor+/255+transpose)。
真实 clip 首帧，100 iters 取均值（预热 10）。
用法: python3 r16_pre_micro.py --clip <avi> --json results/r16_pre_micro.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from infer_dms_pipeline import AclContext, LetterboxPreprocess
from r16_dvpp_pre import DvppLetterbox
from r7_dvpp_smoke import (PIXEL_FORMAT_BGR_888, ACL_MEMCPY_HOST_TO_DEVICE,
                           ACL_MEMCPY_DEVICE_TO_HOST, align_up)


def timeit(fn, n=100, warm=10):
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return round((time.perf_counter() - t0) * 1000 / n, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.clip)
    ok, frame = cap.read()
    cap.release()
    assert ok
    h0, w0 = frame.shape[:2]
    ctx = AclContext()
    cvpre = LetterboxPreprocess(imgsz=640)
    dvpre = DvppLetterbox(imgsz=640)
    r = min(640 / h0, 640 / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    c = dvpre._res(w0, h0, nw, nh)
    in_buf = np.zeros(c["isz"], dtype=np.uint8)
    in_buf.reshape(c["ihs"], c["iws"])[:h0, : w0 * 3] = frame.reshape(h0, w0 * 3)
    out_buf = np.zeros(c["osz"], dtype=np.uint8)
    acl, m = dvpre.acl, dvpre.media

    def h2d():
        acl.rt.memcpy(c["ind"], c["isz"], in_buf.ctypes.data, c["isz"],
                      ACL_MEMCPY_HOST_TO_DEVICE)

    def resize():
        dvpre._set_pic(dvpre.in_pic, c["ind"], c["isz"], w0, h0, c["iws"], c["ihs"])
        dvpre._set_pic(dvpre.out_pic, c["outd"], c["osz"], nw, nh, c["ows"], c["ohs"])
        m.dvpp_vpc_resize_async(dvpre.chan_desc, dvpre.in_pic, dvpre.out_pic,
                                dvpre.resize_cfg, dvpre.stream)
        acl.rt.synchronize_stream(dvpre.stream)

    def d2h():
        acl.rt.memcpy(out_buf.ctypes.data, c["osz"], c["outd"], c["osz"],
                      ACL_MEMCPY_DEVICE_TO_HOST)

    def paste_norm():
        resized = (out_buf.reshape(c["ohs"], c["ows"])[:nh, : nw * 3]
                   .reshape(nh, nw, 3))
        canvas = np.full((640, 640, 3), (114, 114, 114), dtype=np.uint8)
        left, top = (640 - nw) // 2, (640 - nh) // 2
        canvas[top:top + nh, left:left + nw] = resized
        img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        np.expand_dims(np.transpose(img, (2, 0, 1)), 0)

    h2d()
    resize()
    d2h()
    out = {
        "clip": Path(args.clip).name, "frame_wh": [w0, h0], "resize_wh": [nw, nh],
        "ms_mean": {
            "cv_resize": timeit(lambda: cv2.resize(frame, (nw, nh),
                                                   interpolation=cv2.INTER_LINEAR)),
            "cv_full_letterbox": timeit(lambda: cvpre(frame)),
            "dvpp_full_letterbox": timeit(lambda: dvpre(frame)),
            "h2d_pack_memcpy": timeit(h2d),
            "vpc_resize_sync": timeit(resize),
            "d2h_memcpy": timeit(d2h),
            "paste_norm_host": timeit(paste_norm),
        },
    }
    Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    dvpre.destroy()
    ctx.destroy()


if __name__ == "__main__":
    main()