"""
Render code snippets as vector images (SVG + PDF) for the slides.

Text is converted to glyph outlines (Courier New Bold, as in the Keynote deck),
so the images look identical everywhere and need no installed fonts.
Background is transparent; colors match the deck (#004D80 background).

Usage:  python make_code_images.py
"""
import os
from pygments.lexers import PythonLexer
from pygments.token import Keyword, Operator, Comment, String, Number
from fontTools.ttLib import TTFont
from fontTools.pens.basePen import BasePen

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_PATH = "/System/Library/Fonts/Supplemental/Courier New Bold.ttf"
FONT_SIZE = 20.0          # pt; all images use the same size -> scale them equally
LINE_HEIGHT = 1.2         # in units of FONT_SIZE
PAD = 10.0                # pt padding around the code

YELLOW = "#FFF056"        # code color used in the deck
WHITE = "#FFFFFF"
COMMENT = "#BFD2DF"       # light blue-grey also used in the deck
LITERAL = "#9BE8B0"       # numbers / strings (highlighted variant only)
BG_PREVIEW = "#004D80"    # slide background, only for preview files

SNIPPETS = {
    "jax_convention": '''\
import jax, jax.numpy as jnp

def NN_init_params(key, layers):
    params = {'weights': [], 'biases': []}
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        key, subkey = jax.random.split(key)
        params['weights'].append(
            jax.random.normal(subkey, [n_out, n_in]) / jnp.sqrt(n_in))
        params['biases'].append(jnp.zeros(n_out))
    return params

def NN(x, params):
    n = len(params['weights'])
    for i, (w, b) in enumerate(zip(params['weights'], params['biases'])):
        x = w @ x + b
        if i < n - 1:
            x = jnp.tanh(x)
    return x

# initialize & apply
params = NN_init_params(jax.random.key(42), [1, 30, 20, 1])
NN_batch = jax.vmap(NN, in_axes=[0, None])
y = NN_batch(x, params)          # x.shape = [batch, 1]
''',
    "flax_nnx": '''\
import jax.numpy as jnp
from flax import nnx

class MLP(nnx.Module):
    def __init__(self, layers, rngs: nnx.Rngs):
        self.linears = nnx.List([
            nnx.Linear(n_in, n_out, rngs=rngs)
            for n_in, n_out in zip(layers[:-1], layers[1:])])

    def __call__(self, x):
        for linear in self.linears[:-1]:
            x = jnp.tanh(linear(x))
        return self.linears[-1](x)

# initialize & apply
model = MLP([1, 30, 20, 1], rngs=nnx.Rngs(42))
y = model(x)
''',
}


def color_for(ttype, highlighted):
    if not highlighted:
        return YELLOW
    if ttype in Keyword or ttype in Operator.Word:
        return WHITE
    if ttype in Comment:
        return COMMENT
    if ttype in String or ttype in Number:
        return LITERAL
    return YELLOW


class OutlinePen(BasePen):
    """Collects glyph outlines as (op, points) in page coordinates (y down)."""

    def __init__(self, glyphset, scale, dx, dy):
        super().__init__(glyphset)
        self.s, self.dx, self.dy = scale, dx, dy
        self.ops = []

    def _t(self, p):
        return (self.dx + p[0] * self.s, self.dy - p[1] * self.s)

    def _moveTo(self, p):
        self.ops.append(("M", [self._t(p)]))

    def _lineTo(self, p):
        self.ops.append(("L", [self._t(p)]))

    def _curveToOne(self, p1, p2, p3):
        self.ops.append(("C", [self._t(p1), self._t(p2), self._t(p3)]))

    def _closePath(self):
        self.ops.append(("Z", []))

    _endPath = _closePath


def layout(code, highlighted, font):
    """Return ({color: [ops]}, width, height) in pt."""
    upem = font["head"].unitsPerEm
    scale = FONT_SIZE / upem
    cmap = font.getBestCmap()
    glyphset = font.getGlyphSet()
    advance = font["hmtx"][cmap[ord(" ")]][0] * scale
    ascent = font["hhea"].ascent * scale
    line_h = LINE_HEIGHT * FONT_SIZE

    by_color = {}
    col, row, max_col = 0, 0, 0
    for ttype, text in PythonLexer().get_tokens(code.rstrip("\n")):
        color = color_for(ttype, highlighted)
        for ch in text:
            if ch == "\n":
                row, col = row + 1, 0
                continue
            if ch != " ":
                pen = OutlinePen(glyphset, scale,
                                 PAD + col * advance,
                                 PAD + ascent + row * line_h)
                glyphset[cmap[ord(ch)]].draw(pen)
                by_color.setdefault(color, []).extend(pen.ops)
            col += 1
            max_col = max(max_col, col)
    width = 2 * PAD + max_col * advance
    descent = -font["hhea"].descent * scale
    height = 2 * PAD + ascent + row * line_h + descent
    return by_color, width, height


def f(v):
    s = f"{v:.1f}"
    return s[:-2] if s.endswith(".0") else s


def write_svg(path, by_color, w, h, bg=None):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{f(w)}pt" '
             f'height="{f(h)}pt" viewBox="0 0 {f(w)} {f(h)}">']
    if bg:
        parts.append(f'<rect width="100%" height="100%" fill="{bg}"/>')
    for color, ops in by_color.items():
        d = []
        for op, pts in ops:
            d.append(op + " ".join(f"{f(x)} {f(y)}" for x, y in pts))
        parts.append(f'<path fill="{color}" d="{"".join(d)}"/>')
    parts.append("</svg>\n")
    with open(path, "w") as fh:
        fh.write("\n".join(parts))


def write_pdf(path, by_color, w, h, bg=None):
    def rgb(hexcol):
        return " ".join(f(int(hexcol[i:i + 2], 16) / 255) for i in (1, 3, 5))

    lines = []
    if bg:
        lines.append(f"{rgb(bg)} rg 0 0 {f(w)} {f(h)} re f")
    for color, ops in by_color.items():
        lines.append(f"{rgb(color)} rg")
        for op, pts in ops:
            coords = " ".join(f"{f(x)} {f(h - y)}" for x, y in pts)  # flip y
            lines.append({"M": f"{coords} m", "L": f"{coords} l",
                          "C": f"{coords} c", "Z": "h"}[op])
        lines.append("f")
    stream = "\n".join(lines).encode()

    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {f(w)} {f(h)}] "
        f"/Contents 4 0 R /Resources << >> >>".encode(),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    with open(path, "wb") as fh:
        fh.write(out)


def main(preview_dir=None):
    font = TTFont(FONT_PATH)
    for name, code in SNIPPETS.items():
        for highlighted in (False, True):
            stem = f"code_{name}" + ("_highlighted" if highlighted else "")
            by_color, w, h = layout(code, highlighted, font)
            write_svg(os.path.join(HERE, stem + ".svg"), by_color, w, h)
            write_pdf(os.path.join(HERE, stem + ".pdf"), by_color, w, h)
            if preview_dir:
                write_pdf(os.path.join(preview_dir, stem + "_bg.pdf"),
                          by_color, w, h, bg=BG_PREVIEW)
            print(f"{stem}: {w:.0f} x {h:.0f} pt")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
