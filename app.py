"""Buket bunga partikel 3D: Python (NumPy + Flask) membuat titik, WebGL menampilkan."""
import os
from functools import lru_cache
import numpy as np
from flask import Flask, Response

app = Flask(__name__)
rng = np.random.default_rng(7)
GOLDEN = np.pi * (3 - 5 ** 0.5)
CENTER = np.array([0.0, 0.35, 0.0])   # pusat kubah bunga
parts = []                            # tiap baris: x y z r g b jenis

def add(pos, color, kind=0):
    pos = pos.reshape(-1, 3)
    color = np.broadcast_to(color, pos.shape) / 255
    color = np.clip(color * rng.uniform(.9, 1.08, (len(pos), 1)), 0, 1)
    parts.append(np.c_[pos, color, np.full(len(pos), kind)])

def mix(a, b, t):
    t = np.clip(t, 0, 1)[..., None]
    return np.array(a) * (1 - t) + np.array(b) * t

def frame(axis):
    a = axis / np.linalg.norm(axis)
    u = np.cross(a, [0, 0, 1] if abs(a[2]) < .9 else [1, 0, 0])
    u /= np.linalg.norm(u)
    return np.array([u, np.cross(a, u), a])

def polar(r, angle, h):
    return np.stack([r * np.cos(angle), r * np.sin(angle), h], -1)

def lily(origin, axis, size, spin):
    f = frame(axis)
    for k in range(6):
        n = 1700
        s, w = rng.uniform(0, 1, n), rng.uniform(-1, 1, n)
        width = size * .34 * np.sin(np.pi * s ** .8) ** .9 + .004
        x = size * s
        y = w * width
        z = size * (.55 * s - .45 * s ** 3) + np.abs(w) * width * .35 + (k % 2) * .02
        ang = spin + k * np.pi / 3
        local = np.stack([x * np.cos(ang) - y * np.sin(ang), x * np.sin(ang) + y * np.cos(ang), z], -1)
        color = mix([170, 20, 90], [232, 100, 155], s * 1.5)
        color = mix_array(color, [255, 232, 238], (np.abs(w) - .55) * 2.8)
        color[(rng.random(n) < .07) & (s < .6)] = [110, 10, 55]      # bintik
        color[np.abs(w) < .05] = [255, 190, 210]                     # tulang tengah
        add(origin + local @ f, color)
    for k in range(6):                                               # benang sari
        t = np.linspace(0, 1, 60)
        ang = spin + k * np.pi / 3 + .5
        stem = polar(size * .35 * t, np.full(60, ang), size * (.1 + .55 * t - .15 * t * t))
        add(origin + stem @ f, [215, 225, 160])
        add(origin + (stem[-1] + rng.normal(0, .012, (70, 3))) @ f, [190, 85, 25])

def mix_array(colors, b, t):
    t = np.clip(t, 0, 1)[:, None]
    return colors * (1 - t) + np.array(b) * t

def rose(origin, axis, size, dark, light):
    f = frame(axis)
    for k in range(24):
        q = k / 23
        n = 420
        s, w = rng.uniform(0, 1, n), rng.uniform(-1, 1, n)
        angle = k * GOLDEN + w * (1.1 - .35 * q)
        r = size * (.08 + .92 * q) * (.45 + .55 * np.sin(s * np.pi / 2))
        h = size * (.75 - .55 * q) * s * (1 - .25 * w * w)
        add(origin + polar(r, angle, h) @ f, mix(dark, light, s ** 2 * .85 + q * .15))

def leaf(origin, axis, size):
    f = frame(axis)
    n = 700
    s, w = rng.uniform(0, 1, n), rng.uniform(-1, 1, n)
    local = np.stack([w * size * .22 * np.sin(np.pi * s), .25 * size * s * s, size * s], -1)
    color = mix([30, 65, 35], [95, 135, 65], s)
    color[np.abs(w) < .07] = [145, 170, 100]
    add(origin + local @ f, color)

def flowers(count=34):
    for i in range(count):
        t = (i + .5) / count
        y = 1 - .78 * t                        # kubah bagian atas
        rad = (1 - y * y) ** .5
        d = np.array([rad * np.cos(i * GOLDEN), y, rad * np.sin(i * GOLDEN)])
        pos = CENTER + d * np.array([1.3, 1.0, 1.3])
        axis = d + [0, .35, 0]
        if i % 2 == 0:
            lily(pos, axis, rng.uniform(.52, .64), rng.uniform(0, 6.3))
        else:
            dark, light = [([120, 45, 65], [215, 125, 145]), ([160, 125, 95], [238, 218, 190])][(i // 2) % 2]
            rose(pos - d * .08, axis, rng.uniform(.27, .34), dark, light)
        leaf(CENTER + d * .75, d + rng.normal(0, .35, 3), .85)

def wrapping():
    for layer, (top, rmax) in enumerate([(.95, 1.62), (.72, 1.72)]):
        n = 24000
        s, a = rng.uniform(0, 1, n) ** .8, rng.uniform(0, 2 * np.pi, n)
        edge = top + .28 * np.abs(np.sin(a * 3 + layer * 1.6)) ** 3
        y = -1.25 + s * (edge + 1.25)
        r = .22 + (rmax - .22) * s ** .9 + .045 * np.sin(a * 14) * s
        color = mix([170, 85, 120], [240, 170, 195], .35 + .65 * s + .2 * np.sin(a * 14))
        color[s > .975] = [255, 222, 232]
        add(np.stack([r * np.cos(a), y, r * np.sin(a)], -1), color)
    n = 9000                                   # pegangan bawah
    s, a = rng.uniform(0, 1, n), rng.uniform(0, 2 * np.pi, n)
    r = .22 + .28 * s ** 1.5
    add(np.stack([r * np.cos(a), -1.25 - .65 * s, r * np.sin(a)], -1), mix([225, 140, 170], [180, 90, 125], s))

def ribbon():
    n = 2600
    for side in (-1, 1):
        t, w = rng.uniform(0, 2 * np.pi, n), rng.uniform(-.045, .045, n)
        x = side * .42 * (1 - np.cos(t)) / 2
        y = -1.25 + .14 * np.sin(t) + w
        add(np.stack([x, y, .29 + .07 * np.sin(t / 2)], -1), [250, 238, 240])
        s = rng.uniform(0, 1, n)
        add(np.stack([side * (.04 + .24 * s) + w, -1.27 - .6 * s, .31 + .1 * s], -1), [244, 228, 232])
    add(rng.normal([0, -1.25, .34], .035, (700, 3)), [255, 244, 246])

def butterflies():
    # posisi lokal sayap; gerakan terbang dihitung di shader
    for kind in (1, 2):
        n = 2600
        t = rng.uniform(0, 2 * np.pi, n)
        r = np.sqrt(rng.random(n))
        shape = .16 + .13 * np.abs(np.sin(t)) + .06 * np.cos(2 * t)
        side = rng.choice([-1, 1], n)
        x = side * np.abs(np.cos(t)) * shape * r * 1.3
        z = np.sin(t) * shape * r * 1.2
        color = mix([60, 190, 255], [15, 70, 200], r)
        color[r > .88] = [10, 15, 40]
        add(np.stack([x, np.zeros(n), z], -1), color, kind)

@lru_cache(maxsize=1)
def build():
    flowers(); wrapping(); ribbon(); butterflies()
    return np.vstack(parts).astype("<f4").tobytes()

PAGE = """<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Buket Bunga</title>
<style>body{margin:0;background:#000;overflow:hidden}canvas{width:100vw;height:100vh;height:100dvh;touch-action:none}</style>
<canvas id=c></canvas>
<script>
const c=document.getElementById('c'),gl=c.getContext('webgl');
const vs=`attribute vec3 p,col;attribute float k;uniform float t,a,asp,dpr,zoom;varying vec3 v;
void main(){vec3 q=p;
 if(k>.5){float f=sin(t*11.+k*2.)*.9,x=abs(p.x);q=vec3(sign(p.x)*x*cos(f),x*sin(f),p.z);
  float o=t*.55+k*3.14;q+=vec3(cos(o)*1.75,1.05+.45*sin(o*1.7+k),sin(o)*1.75);}
 float seed=fract(sin(dot(p,vec3(12.9,78.2,37.7)))*43758.5);
 float g=smoothstep(0.,1.,clamp((t-seed*1.6-(p.y+2.)*.55)/1.8,0.,1.));
 float ang=seed*40.+t;
 vec3 from=vec3(cos(ang)*(1.+seed*2.),-2.4+seed,sin(ang)*(1.+seed*2.));
 q=mix(from,q,g);
 float cs=cos(a),sn=sin(a);q=vec3(cs*q.x+sn*q.z,q.y,cs*q.z-sn*q.x);
 float cx=cos(.38),sx=sin(.38);q=vec3(q.x,cx*q.y-sx*q.z,sx*q.y+cx*q.z);
 float d=7.-q.z,f=2.9*zoom*min(1.,asp*1.25);
 gl_Position=vec4(q.x*f/asp,q.y*f,-q.z*.2*d,d);
 gl_PointSize=dpr*13.*zoom/d*(g<1.?.7:1.);
 v=col*(.82+.22*clamp(q.z,-1.,1.));}`;
const fs=`precision mediump float;varying vec3 v;void main(){
 if(length(gl_PointCoord-.5)>.5)discard;gl_FragColor=vec4(v,1.);}`;
const pr=gl.createProgram();
for(const[type,src]of[[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
 const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);gl.attachShader(pr,s);}
gl.linkProgram(pr);gl.useProgram(pr);gl.enable(gl.DEPTH_TEST);gl.clearColor(0,0,0,1);
const U=n=>gl.getUniformLocation(pr,n);
let angle=0,zoom=1,drag=null,last=0,start=0;
c.onpointerdown=e=>{drag=e.clientX;c.setPointerCapture(e.pointerId)};
c.onpointermove=e=>{if(drag!==null){angle+=(e.clientX-drag)*.01;drag=e.clientX}};
c.onpointerup=c.onpointercancel=()=>drag=null;
c.onwheel=e=>zoom=Math.min(2.5,Math.max(.6,zoom-e.deltaY*.001));
c.ondblclick=()=>start=0;
fetch('points.bin').then(r=>r.arrayBuffer()).then(data=>{
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
 for(const[n,size,off]of[['p',3,0],['col',3,12],['k',1,24]]){
  const l=gl.getAttribLocation(pr,n);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,size,gl.FLOAT,false,28,off);}
 const count=data.byteLength/28;
 requestAnimationFrame(function draw(ms){
  const now=ms/1000;start=start||now;
  if(drag===null)angle+=Math.min(now-last,.05)*.35;last=now;
  const dpr=Math.min(devicePixelRatio,2),w=c.clientWidth*dpr|0,h=c.clientHeight*dpr|0;
  if(c.width!=w||c.height!=h){c.width=w;c.height=h;gl.viewport(0,0,w,h);}
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.uniform1f(U('t'),now-start);gl.uniform1f(U('a'),angle);gl.uniform1f(U('asp'),w/h);
  gl.uniform1f(U('dpr'),h/800);gl.uniform1f(U('zoom'),zoom);
  gl.drawArrays(gl.POINTS,0,count);requestAnimationFrame(draw);});
});
</script>"""

@app.get("/")
def index():
    return PAGE

@app.get("/points.bin")
def points():
    return Response(build(), mimetype="application/octet-stream")

build()  # siapkan titik sekali saat server menyala

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
