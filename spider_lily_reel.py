"""Procedurally render a cinematic red spider lily reel.

Requires Python 3.10+, Pillow, NumPy, and FFmpeg on PATH.
Run: python spider_lily_reel.py
Optional: python spider_lily_reel.py --output my_lily.mp4 --seconds 8
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


W, H = 720, 1280
FPS = 30


def ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def cubic(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (u**3 * p0[0] + 3*u*u*t*p1[0] + 3*u*t*t*p2[0] + t**3*p3[0],
            u**3 * p0[1] + 3*u*u*t*p1[1] + 3*u*t*t*p2[1] + t**3*p3[1])


def curve_points(p0, p1, p2, p3, count=70):
    return [cubic(p0, p1, p2, p3, i/(count-1)) for i in range(count)]


def make_background(seed=14):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((x-W*.51)/(W*.8))**2 + ((y-H*.40)/(H*.72))**2)
    glow = np.exp(-d*3.0)
    red_aura = np.exp(-(((x-W*.50)/(W*.53))**2 + ((y-H*.43)/(H*.39))**2)*2.8)
    bottom = np.clip(y/H, 0, 1)
    arr = np.empty((H, W, 3), np.float32)
    arr[...,0] = 5 + glow*13 + red_aura*34 + bottom*2
    arr[...,1] = 10 + glow*12 + red_aura*3 + bottom*7
    arr[...,2] = 22 + glow*20 + red_aura*5 + bottom*8
    arr += rng.normal(0, 1.25, (H,W,1))
    image = Image.fromarray(np.uint8(np.clip(arr, 0, 255)), 'RGB').convert('RGBA')

    # Distant out-of-focus garden lights.
    bokeh = Image.new('RGBA', (W,H), (0,0,0,0))
    bd = ImageDraw.Draw(bokeh)
    for _ in range(62):
        bx = int(rng.integers(-20, W+20)); by = int(rng.integers(20, H-60))
        rad = int(rng.choice([2,3,4,6,8,11,15]))
        col = rng.choice([(205,53,72,70),(243,100,62,62),(226,170,83,75),(71,142,160,70)])
        bd.ellipse((bx-rad,by-rad,bx+rad,by+rad), fill=tuple(int(c) for c in col))
    image.alpha_composite(bokeh.filter(ImageFilter.GaussianBlur(12)))
    # Vignette to keep the eye on the bloom.
    yy, xx = np.mgrid[0:H,0:W]
    vignette = np.clip(1 - (((xx-W/2)/(W*.8))**2 + ((yy-H*.47)/(H*.8))**2)*.42, .52, 1)
    a = np.asarray(image.convert('RGB')).astype(np.float32) * vignette[...,None]
    return Image.fromarray(np.uint8(np.clip(a,0,255)), 'RGB').convert('RGBA')


def draw_stem_and_leaves(layer, sway=0.0):
    d = ImageDraw.Draw(layer)
    # Slender central stem, softly rim-lit.
    stem = curve_points((360,650),(354,820),(371,1000),(353+sway,1202),100)
    d.line(stem, fill=(22,76,56,255), width=11, joint='curve')
    d.line([(x-2,y) for x,y in stem], fill=(103,139,73,190), width=2)

    # Strap-shaped leaves with tapered silhouettes and a fine central vein.
    leaves = [
        ((358,860),(316,940),(250,1030),(151,1158),58,(18,74,48,255)),
        ((361,901),(411,960),(462,1061),(550,1180),64,(23,92,57,255)),
        ((356,981),(326,1040),(306,1110),(288,1205),38,(17,63,46,235)),
    ]
    for p0,p1,p2,p3,width,color in leaves:
        edge_a=[]; edge_b=[]; center=[]
        for i in range(90):
            t=i/89; cx,cy=cubic(p0,p1,p2,p3,t)
            dx,dy=cubic(p0,p1,p2,p3,min(1,t+.004))[0]-cx,cubic(p0,p1,p2,p3,min(1,t+.004))[1]-cy
            norm=math.hypot(dx,dy) or 1
            taper=(math.sin(math.pi*t)**.75)*width*.5
            taper *= 0.82 + .18*math.sin(t*18+1)
            nx,ny=-dy/norm,dx/norm
            edge_a.append((cx+nx*taper,cy+ny*taper)); edge_b.append((cx-nx*taper,cy-ny*taper)); center.append((cx,cy))
        poly=edge_a+edge_b[::-1]
        d.polygon(poly, fill=color)
        d.line(center, fill=(108,151,78,185), width=2)
        d.line([(x-2,y) for x,y in center], fill=(9,43,35,145), width=2)


def petal_geometry(angle, length, width, phase, bloom, sway):
    a=math.radians(angle); ca,sa=math.cos(a),math.sin(a)
    left=[]; right=[]; center=[]
    for i in range(100):
        t=i/99
        x=length*t
        y=(-24*math.sin(math.pi*t)+18*math.sin(t*math.pi*2+phase)*math.sin(math.pi*t))
        y += 12*t*t
        w=width*(math.sin(math.pi*t)**.72)*(0.85+.15*math.sin(t*math.pi*13+phase))
        cx=360+(x*ca-y*sa)*bloom + sway*math.sin(t*math.pi)
        cy=565+(x*sa+y*ca)*bloom
        nx,ny=-sa,ca
        center.append((cx,cy))
        left.append((cx+nx*w*bloom,cy+ny*w*bloom))
        right.append((cx-nx*w*bloom,cy-ny*w*bloom))
    return left+right[::-1], center, left, right


def draw_bloom(layer, seconds, total):
    d=ImageDraw.Draw(layer)
    phase=seconds/total
    bloom=.34+.66*ease(seconds/1.9)
    sway=3.0*math.sin(seconds*1.5)
    # A warm glow behind the flower center.
    glow=Image.new('RGBA',(W,H),(0,0,0,0)); gd=ImageDraw.Draw(glow)
    gd.ellipse((245,450,475,680),fill=(247,39,52,88))
    layer.alpha_composite(glow.filter(ImageFilter.GaussianBlur(48)))

    # Six long, recurved, subtly ruffled tepals.
    petals=[]
    for i in range(6):
        angle=-151+i*60
        length=[330,365,348,322,360,342][i]
        width=[43,38,44,40,42,38][i]
        poly,center,left,right=petal_geometry(angle,length,width,i*1.7,bloom,sway)
        petals.append((poly,center,left,right,i))
    # Far petals behind the filaments and front petals.
    for poly,center,left,right,i in petals:
        d.polygon(poly, fill=(73,9,29,255))
        offset=[(x+3,y+5) for x,y in poly]
        d.polygon(offset, fill=(108,13,38,255))
        # Red petal surface and a velvety central highlight.
        d.line(center, fill=(229,38,66,245), width=max(2,int(7*bloom)))
        for j in (0.27,0.48,0.68,0.84):
            k=int(j*(len(center)-1))
            p=max(0,k-8); q=min(len(center)-1,k+8)
            d.line(center[p:q], fill=(250,83,97,125), width=max(1,int(2*bloom)))
        d.line(left[8:-12], fill=(239,63,81,130), width=1)

    # Filaments: curved, red-pink threads ending in tiny golden anthers.
    filament_layer=Image.new('RGBA',(W,H),(0,0,0,0)); fd=ImageDraw.Draw(filament_layer)
    tips=[]
    for i in range(13):
        ang=math.radians(-166+i*27.5)
        length=178 + 64*(.5+.5*math.sin(i*2.3))
        p0=(360,565)
        p3=(360+math.cos(ang)*length*bloom,565+math.sin(ang)*length*bloom)
        p1=(360+math.cos(ang-.38)*length*.42*bloom,565+math.sin(ang-.38)*length*.42*bloom)
        p2=(360+math.cos(ang+.24)*length*.78*bloom,565+math.sin(ang+.24)*length*.78*bloom)
        pts=curve_points(p0,p1,p2,p3,55)
        fd.line(pts,fill=(255,111,116,220),width=max(1,int(2*bloom)))
        fd.line([(x+1,y) for x,y in pts],fill=(255,196,146,120),width=1)
        tips.append(p3)
    layer.alpha_composite(filament_layer.filter(ImageFilter.GaussianBlur(2)))
    layer.alpha_composite(filament_layer)
    for i,(x,y) in enumerate(tips):
        r=4.3*bloom
        d.ellipse((x-r*1.8,y-r*1.8,x+r*1.8,y+r*1.8),fill=(255,113,42,85))
        d.ellipse((x-r,y-r,x+r,y+r),fill=(255,196,91,255),outline=(255,232,157,255),width=1)
        d.ellipse((x-r*.42,y-r*.55,x+r*.05,y-r*.08),fill=(255,246,190,210))
    # Seed pod and the base of the bloom.
    d.ellipse((346,548,374,581),fill=(170,39,44,255),outline=(244,107,94,230),width=2)


def load_font(size, serif=False):
    candidates = ([r'C:\Windows\Fonts\georgia.ttf',r'C:\Windows\Fonts\times.ttf'] if serif else
                  [r'C:\Windows\Fonts\segoeui.ttf',r'C:\Windows\Fonts\arial.ttf'])
    for name in candidates:
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default()


def add_title(frame, seconds, total):
    # Restrained editorial title, fading in once the bloom has opened.
    alpha=int(238*ease((seconds-.25)/.9)*(1-ease((seconds-total+.65)/.55)))
    if alpha < 2: return
    overlay=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(overlay)
    title='RED SPIDER LILY'
    font=load_font(35,serif=True)
    box=d.textbbox((0,0),title,font=font,stroke_width=1)
    x=(W-(box[2]-box[0]))//2
    d.text((x,92),title,font=font,fill=(255,244,231,alpha),stroke_width=1,stroke_fill=(34,8,20,alpha))
    sub='A BLOOM AFTER DARK'
    sf=load_font(15)
    sb=d.textbbox((0,0),sub,font=sf)
    sx=(W-(sb[2]-sb[0]))//2
    d.text((sx,140),sub,font=sf,fill=(230,179,158,int(alpha*.88)))
    frame.alpha_composite(overlay)


def draw_particles(frame, seconds, seed=29):
    rng=np.random.default_rng(seed)
    d=ImageDraw.Draw(frame,'RGBA')
    # Deterministic, drifting pollen makes the still garden feel alive.
    for i in range(24):
        base_x=float(rng.uniform(70,W-70)); base_y=float(rng.uniform(260,1030))
        speed=float(rng.uniform(.35,1.2)); radius=float(rng.choice([1.2,1.6,2,2.7]))
        x=base_x+math.sin(seconds*speed+i)*13
        y=(base_y-seconds*(8+4*speed)+i*43)%(H-300)+150
        a=int(95+75*(.5+.5*math.sin(seconds*2+i)))
        d.ellipse((x-radius*2,y-radius*2,x+radius*2,y+radius*2),fill=(255,168,94,int(a*.23)))
        d.ellipse((x-radius,y-radius,x+radius,y+radius),fill=(255,217,151,a))


def make_music(path: Path, seconds: float):
    rate=48000; count=int(rate*seconds)
    t=np.arange(count,dtype=np.float32)/rate
    fade=np.minimum(1,t/.8)*np.minimum(1,(seconds-t)/1.0)
    swell=.72+.28*np.sin(np.pi*np.minimum(t/seconds,1))
    mono=(.055*np.sin(2*np.pi*110*t)+.035*np.sin(2*np.pi*164.81*t+.3)+
          .018*np.sin(2*np.pi*220*t+.8)+.012*np.sin(2*np.pi*329.63*t+1.4)+
          .007*np.sin(2*np.pi*440*t+2.1))*fade*swell
    # A soft, self-generated high chime as the petals finish opening.
    bell_t=t-2.1
    bell=np.where(bell_t>0,.028*np.exp(-bell_t*2.7)*np.sin(2*np.pi*659.25*bell_t),0)
    mono=np.clip(mono+bell, -.95,.95)
    stereo=np.stack((mono*.98,mono),axis=1)
    pcm=np.int16(stereo*32767)
    with wave.open(str(path),'wb') as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(rate); f.writeframes(pcm.tobytes())


def render(output: Path, seconds: float):
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('FFmpeg was not found. Install FFmpeg and add it to PATH.')
    frame_count=round(seconds*FPS)
    background=make_background()
    static=background.copy()
    draw_stem_and_leaves(static)
    flower=Image.new('RGBA',(W,H),(0,0,0,0))
    draw_bloom(flower,2.4,seconds)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='spider_lily_') as td:
        temp=Path(td); silent=temp/'picture.mp4'; music=temp/'ambience.wav'
        cmd=[ffmpeg,'-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
             '-an','-c:v','libx264','-preset','medium','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(silent)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for i in range(frame_count):
                now=i/FPS
                frame=static.copy()
                bloom_scale=.72+.28*ease(now/1.65)
                if bloom_scale < .999:
                    nw,nh=int(W*bloom_scale),int(H*bloom_scale)
                    moving_flower=flower.resize((nw,nh),Image.Resampling.LANCZOS)
                    fx=int(360*bloom_scale-360); fy=int(565*bloom_scale-565)
                    bloom_canvas=Image.new('RGBA',(W,H),(0,0,0,0))
                    bloom_canvas.alpha_composite(moving_flower,(fx,fy))
                    frame.alpha_composite(bloom_canvas)
                else:
                    frame.alpha_composite(flower)
                draw_particles(frame,now)
                add_title(frame,now,seconds)
                # Very slow push-in and a gentle drift, like a macro camera move.
                zoom=1.0+.025*ease(now/seconds)
                nw,nh=int(W*zoom),int(H*zoom)
                frame=frame.resize((nw,nh),Image.Resampling.LANCZOS)
                ox=(nw-W)//2; oy=(nh-H)//2-int(4*math.sin(now*.7))
                frame=frame.crop((ox,oy,ox+W,oy+H)).convert('RGB')
                proc.stdin.write(np.asarray(frame,dtype=np.uint8).tobytes())
                if i % FPS == FPS-1:
                    print(f'Rendering frame {i+1}/{frame_count}',flush=True)
        except BrokenPipeError as e:
            raise RuntimeError('FFmpeg stopped while receiving frames.') from e
        finally:
            if proc.stdin:
                proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('FFmpeg could not encode the video stream.')
        make_music(music,seconds)
        mux=[ffmpeg,'-y','-i',str(silent),'-i',str(music),'-map','0:v:0','-map','1:a:0',
             '-c:v','copy','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',str(output)]
        subprocess.run(mux,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def main():
    parser=argparse.ArgumentParser(description='Render a cinematic red spider lily vertical reel.')
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('spider_lily_reel.mp4'))
    parser.add_argument('--seconds',type=float,default=8.0)
    args=parser.parse_args()
    if args.seconds<4 or args.seconds>30:
        parser.error('--seconds must be between 4 and 30')
    render(args.output,args.seconds)
    print(f'Rendered {args.output.resolve()} ({W}x{H}, {args.seconds:g}s, vertical 9:16)')


if __name__=='__main__':
    main()
