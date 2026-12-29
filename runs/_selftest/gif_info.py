from PIL import Image
import glob, os
files = sorted(glob.glob('runs/demo/*.gif') + glob.glob('runs/viz/*.gif') + glob.glob('runs/eval/replays/*.gif'))
for f in files:
    try:
        im = Image.open(f)
        n = getattr(im, 'n_frames', 1)
        print('%-58s frames=%-4d size=%dx%d bytes=%d' % (f, n, im.width, im.height, os.path.getsize(f)))
    except Exception as e:
        print(f, 'ERR', e)
