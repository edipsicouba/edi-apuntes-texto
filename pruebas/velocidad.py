"""Mide cuánto tardan los modelos de lectura en las máquinas de GitHub, con renglones inventados (ningún texto real)."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

MOD = os.environ.get('MODELOS', '.')


def lineas(n=49):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', 40)
    v = []
    for i in range(n):
        im = Image.new('L', (1500 if i % 9 else 700, 62), 255)
        ImageDraw.Draw(im).text((8, 6), 'La prueba mide el tiempo que tarda en leer un renglón de este largo, nada más ' + str(i), font=f, fill=20)
        v.append(np.array(im))
    return v


def tensor(im, alto=48):
    from PIL import Image
    w = max(16, round(im.shape[1] * alto / im.shape[0]))
    W = (w + 31) // 32 * 32
    x = np.zeros((1, 3, alto, W), np.float32)
    x[0, :, :, :w] = np.asarray(Image.fromarray(im).resize((w, alto), Image.BILINEAR), np.float32) / 127.5 - 1
    return x


def uno(a):
    motor, mod, k = a
    X = [tensor(x) for x in lineas()]
    f = os.path.join(MOD, mod)
    if motor == 'ort':
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        s = ort.InferenceSession(f, o, providers=['CPUExecutionProvider'])
        n = s.get_inputs()[0].name
        corre = lambda x: s.run(None, {n: x})
    else:
        import openvino as ov
        r = ov.Core().compile_model(f, 'CPU', {'INFERENCE_NUM_THREADS': 1, 'PERFORMANCE_HINT': 'LATENCY', 'ENABLE_CPU_PINNING': False}).create_infer_request()
        corre = lambda x: r.infer({0: x})
    for x in X:
        corre(x)
    t = time.time()
    for x in X:
        corre(x)
    return time.time() - t


if __name__ == '__main__':
    os.system("grep -m1 'model name' /proc/cpuinfo; nproc; free -g | sed -n 2p; grep -m1 flags /proc/cpuinfo | tr ' ' '\\n' | grep -i 'avx\\|amx\\|vnni' | tr '\\n' ' '; echo")
    for mod in sys.argv[1:]:
        for motor in ('ort', 'ov'):
            for np_ in (1, 4):
                with ProcessPoolExecutor(np_) as ex:
                    try:
                        v = list(ex.map(uno, [(motor, mod, k) for k in range(np_)]))
                        print(f'{mod:32} {motor:4} {np_} a la vez: {sum(v) / len(v):6.2f} s por página de 49 renglones → {sum(v) / len(v) / np_:5.2f} s de máquina', flush=True)
                    except Exception as e:
                        print(mod, motor, np_, 'falla', type(e).__name__, str(e)[:300], flush=True)
