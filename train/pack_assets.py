import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W_PATH = os.path.join(ROOT, "data", "viato-weights.bin")
B_PATH = os.path.join(ROOT, "data", "viato-book.bin")
OUT_C  = os.path.join(ROOT, "src", "embedded_assets.c")
OUT_H  = os.path.join(ROOT, "src", "embedded_assets.h")

def emit_array(f, name, data):
    f.write(f"const unsigned int {name}_LEN = {len(data)}u;\n")
    f.write(f"__attribute__((aligned(8))) const unsigned char {name}[{len(data)}] = {{\n")
    # Fast chunked formatting (24 bytes per line)
    lines = []
    for i in range(0, len(data), 24):
        chunk = data[i:i+24]
        lines.append("  " + ",".join(str(b) for b in chunk))
    f.write(",\n".join(lines))
    f.write("\n};\n\n")

def main():
    with open(W_PATH, "rb") as f:
        w = f.read()
    with open(B_PATH, "rb") as f:
        b = f.read()

    with open(OUT_H, "w", encoding="utf-8") as h:
        h.write("#ifndef VIATO_EMBEDDED_ASSETS_H\n#define VIATO_EMBEDDED_ASSETS_H\n\n")
        h.write("extern const unsigned int VIATO_WEIGHTS_DATA_LEN;\n")
        h.write("extern const unsigned char VIATO_WEIGHTS_DATA[];\n")
        h.write("extern const unsigned int VIATO_BOOK_DATA_LEN;\n")
        h.write("extern const unsigned char VIATO_BOOK_DATA[];\n\n")
        h.write("#endif\n")

    with open(OUT_C, "w", encoding="utf-8") as c:
        c.write('#include "embedded_assets.h"\n\n')
        emit_array(c, "VIATO_WEIGHTS_DATA", w)
        emit_array(c, "VIATO_BOOK_DATA", b)

    print(f"Packed embedded_assets.c: weights={len(w)}B ({len(w)/1024:.1f}KB), book={len(b)}B ({len(b)/1024:.1f}KB), total={(len(w)+len(b))/1024:.1f}KB")

if __name__ == "__main__":
    main()
