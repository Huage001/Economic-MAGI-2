import json, subprocess, sys
from pathlib import Path
import numpy as np
import imageio_ffmpeg
path=Path(sys.argv[1])
p=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))
v=next(s for s in p['streams'] if s['codec_type']=='video')
a=next(s for s in p['streams'] if s['codec_type']=='audio')
assert (v['codec_name'],v['width'],v['height'],int(v['nb_frames']))==('h264',896,512,25), v
assert a['codec_name']=='aac' and int(a['sample_rate'])==44100 and a['channels']==2, a
assert abs(float(p['format']['duration'])-2)<.15
ff=imageio_ffmpeg.get_ffmpeg_exe()
def read(*args):
    return subprocess.check_output([ff,'-v','error','-xerror','-i',str(path),*args,'pipe:1'])
frames=np.frombuffer(read('-an','-vf','scale=112:64','-pix_fmt','rgb24','-f','rawvideo'),dtype=np.uint8).reshape(-1,64,112,3).astype(np.float32)
audio=np.frombuffer(read('-vn','-f','f32le'),dtype=np.float32)
motion=np.abs(np.diff(frames,axis=0)).mean()
assert frames.shape[0]==25 and frames.std()>1 and motion>0.01
assert len(audio)>160000 and np.isfinite(audio).all() and np.max(np.abs(audio))>1e-6
print(json.dumps(dict(output=str(path.resolve()),bytes=path.stat().st_size,video="H.264 896x512",frames=25,fps=v['avg_frame_rate'],duration=float(p['format']['duration']),audio="AAC 44100 Hz stereo",mean_frame_change=float(motion)),indent=2))
