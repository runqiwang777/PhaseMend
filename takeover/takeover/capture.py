"""Capture only the MuJoCo X11 window whose PID belongs to this session."""
import ctypes as C
import re
import struct
import subprocess
import zlib


def capture_simulator(pid, destination, env):
    tree=subprocess.check_output(['xwininfo','-root','-tree'],env=env,text=True,timeout=3)
    candidates=[]
    for line in tree.splitlines():
        if 'MuJoCo' not in line:
            continue
        m=re.search(r'0x[0-9a-fA-F]+',line)
        if not m:
            continue
        wid=m.group()
        prop=subprocess.check_output(['xprop','-id',wid,'_NET_WM_PID'],env=env,text=True,timeout=3)
        if re.search(r'=\s*'+str(pid)+r'\b',prop):
            candidates.append(int(wid,16))
    if len(candidates)!=1:
        raise RuntimeError('Cannot uniquely verify owned MuJoCo window')
    class XImage(C.Structure):
        _fields_=[('width',C.c_int),('height',C.c_int),('xoffset',C.c_int),('format',C.c_int),
                  ('data',C.c_void_p),('byte_order',C.c_int),('bitmap_unit',C.c_int),
                  ('bitmap_bit_order',C.c_int),('bitmap_pad',C.c_int),('depth',C.c_int),
                  ('bytes_per_line',C.c_int),('bits_per_pixel',C.c_int),
                  ('red_mask',C.c_ulong),('green_mask',C.c_ulong),('blue_mask',C.c_ulong)]
    x=C.CDLL('libX11.so.6')
    x.XOpenDisplay.argtypes=[C.c_char_p];x.XOpenDisplay.restype=C.c_void_p
    x.XCloseDisplay.argtypes=[C.c_void_p]
    x.XGetImage.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_int,C.c_uint,C.c_uint,C.c_ulong,C.c_int]
    x.XGetImage.restype=C.POINTER(XImage)
    x.XDestroyImage.argtypes=[C.POINTER(XImage)]
    display=x.XOpenDisplay(None)
    if not display:
        raise RuntimeError('Cannot open X11 display')
    img=None
    try:
        geometry=subprocess.check_output(['xwininfo','-id',hex(candidates[0])],env=env,text=True,timeout=3)
        width=int(re.search(r'Width:\s+(\d+)',geometry)[1])
        height=int(re.search(r'Height:\s+(\d+)',geometry)[1])
        img=x.XGetImage(display,candidates[0],0,0,width,height,C.c_ulong(-1).value,2)
        if not img or img.contents.bits_per_pixel!=32 or img.contents.byte_order!=0:
            raise RuntimeError('Unsupported X11 pixel format')
        import numpy as np
        raw=C.string_at(img.contents.data,img.contents.bytes_per_line*height)
        pixels=np.frombuffer(raw,dtype='<u4').reshape(height,img.contents.bytes_per_line//4)[:,:width]
        channels=[]
        for mask in (img.contents.red_mask,img.contents.green_mask,img.contents.blue_mask):
            shift=(mask&-mask).bit_length()-1
            channels.append(((pixels&mask)>>shift).astype('u1'))
        rgb=np.stack(channels,axis=-1)
        def chunk(kind,data):
            return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
        scanlines=b''.join(b'\0'+row.tobytes() for row in rgb)
        png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))
        png+=chunk(b'IDAT',zlib.compress(scanlines,6))+chunk(b'IEND',b'')
        destination.write_bytes(png)
        return dict(width=width,height=height,pid=pid,window_id=hex(candidates[0]))
    finally:
        if img:
            x.XDestroyImage(img)
        x.XCloseDisplay(display)
