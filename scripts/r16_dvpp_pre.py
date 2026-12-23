# -*- coding: utf-8 -*-
"""R14 · T3 DVPP letterbox 预处理（板端）：resize  offload 到 VPC，paste/normalize 留 Host。

与 R7 DvppVpc 的区别：不做 acl.init/set_device/create_context/finalize——
复用 infer_dms_pipeline.AclContext 已建立的全局环境，只创建自己的 stream/通道/desc/显存，
destroy 也只释放这些（避免把推理上下文一起 finalize 掉）。
stride 对齐与 BGR888 打包格式沿用 R7 实测结论（width_stride 16B、height_stride 2）。
插值为双线性（VPC_PT_LINEAR），与 cv2.INTER_LINEAR 数值近似但不逐像素相等（R7 已测）。
"""
import numpy as np

from r7_dvpp_smoke import (PIXEL_FORMAT_BGR_888, DVPP_CHNMODE_VPC, VPC_PT_LINEAR,
                           ACL_MEMCPY_HOST_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST,
                           align_up)


class DvppLetterbox:
    """frame(BGR uint8) -> (1,3,640,640) float32 RGB /255 tensor, r, (left, top)。"""

    def __init__(self, imgsz=640, color=(114, 114, 114)):
        import acl
        self.acl, self.media = acl, acl.media
        self.imgsz, self.color = imgsz, color
        self.stream, ret = acl.rt.create_stream()
        assert ret == 0, f"create_stream -> {ret}"
        self.chan_desc = self.media.dvpp_create_channel_desc()
        assert self.chan_desc
        assert self.media.dvpp_set_channel_desc_mode(self.chan_desc, DVPP_CHNMODE_VPC) == 0
        assert self.media.dvpp_create_channel(self.chan_desc) == 0
        self.resize_cfg = self.media.dvpp_create_resize_config()
        assert self.resize_cfg
        assert self.media.dvpp_set_resize_config_interpolation(
            self.resize_cfg, VPC_PT_LINEAR) == 0
        self.in_pic = self.media.dvpp_create_pic_desc()
        self.out_pic = self.media.dvpp_create_pic_desc()
        assert self.in_pic and self.out_pic
        self.cache = {}          # (w,h,nw,nh) -> 显存/stride 资源
        self.last_resized = None  # 供数值对照（uint8 BGR）

    def _res(self, w, h, nw, nh):
        key = (w, h, nw, nh)
        if key not in self.cache:
            iws, ihs = align_up(w * 3, 16), align_up(h, 2)
            ows, ohs = align_up(nw * 3, 16), align_up(nh, 2)
            isz, osz = iws * ihs, ows * ohs
            ind, r1 = self.media.dvpp_malloc(isz)
            outd, r2 = self.media.dvpp_malloc(osz)
            assert r1 == 0 and r2 == 0, f"dvpp_malloc -> {r1},{r2}"
            self.cache[key] = dict(ind=ind, outd=outd, isz=isz, osz=osz,
                                   iws=iws, ihs=ihs, ows=ows, ohs=ohs)
        return self.cache[key]

    def _set_pic(self, pic, data, size, w, h, ws, hs):
        m = self.media
        for r, name in ((m.dvpp_set_pic_desc_data(pic, data), "data"),
                        (m.dvpp_set_pic_desc_size(pic, size), "size"),
                        (m.dvpp_set_pic_desc_format(pic, PIXEL_FORMAT_BGR_888), "fmt"),
                        (m.dvpp_set_pic_desc_width(pic, w), "w"),
                        (m.dvpp_set_pic_desc_height(pic, h), "h"),
                        (m.dvpp_set_pic_desc_width_stride(pic, ws), "ws"),
                        (m.dvpp_set_pic_desc_height_stride(pic, hs), "hs")):
            assert r == 0, f"set_pic_desc_{name} -> {r}"

    def __call__(self, frame):
        import cv2
        h0, w0 = frame.shape[:2]
        r = min(self.imgsz / h0, self.imgsz / w0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        c = self._res(w0, h0, nw, nh)
        in_buf = np.zeros(c["isz"], dtype=np.uint8)
        in_buf.reshape(c["ihs"], c["iws"])[:h0, : w0 * 3] = \
            np.ascontiguousarray(frame).reshape(h0, w0 * 3)
        assert self.acl.rt.memcpy(c["ind"], c["isz"], in_buf.ctypes.data, c["isz"],
                                  ACL_MEMCPY_HOST_TO_DEVICE) == 0
        self._set_pic(self.in_pic, c["ind"], c["isz"], w0, h0, c["iws"], c["ihs"])
        self._set_pic(self.out_pic, c["outd"], c["osz"], nw, nh, c["ows"], c["ohs"])
        assert self.media.dvpp_vpc_resize_async(self.chan_desc, self.in_pic,
                                                self.out_pic, self.resize_cfg,
                                                self.stream) == 0
        assert self.acl.rt.synchronize_stream(self.stream) == 0
        out_buf = np.zeros(c["osz"], dtype=np.uint8)
        assert self.acl.rt.memcpy(out_buf.ctypes.data, c["osz"], c["outd"], c["osz"],
                                  ACL_MEMCPY_DEVICE_TO_HOST) == 0
        resized = (out_buf.reshape(c["ohs"], c["ows"])[:nh, : nw * 3]
                   .reshape(nh, nw, 3).copy())
        self.last_resized = resized
        canvas = np.full((self.imgsz, self.imgsz, 3), self.color, dtype=np.uint8)
        left, top = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas[top:top + nh, left:left + nw] = resized
        img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.expand_dims(np.transpose(img, (2, 0, 1)), 0), r, (left, top)

    def destroy(self):
        m = self.media
        for c in self.cache.values():
            m.dvpp_free(c["ind"])
            m.dvpp_free(c["outd"])
        m.dvpp_destroy_resize_config(self.resize_cfg)
        m.dvpp_destroy_pic_desc(self.in_pic)
        m.dvpp_destroy_pic_desc(self.out_pic)
        m.dvpp_destroy_channel(self.chan_desc)
        m.dvpp_destroy_channel_desc(self.chan_desc)
        self.acl.rt.destroy_stream(self.stream)