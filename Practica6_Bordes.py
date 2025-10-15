

from PIL import Image
import os
import math

def clamp(v, lo=0, hi=255):
    if v < lo: return lo
    if v > hi: return hi
    return int(round(v))

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Cargamos y convertimos a gris

def cargar_imagen_gris(ruta):
    """
    Carga imagen con PIL y regresa una matriz (lista de listas) de enteros [0..255].
    Conversión a gris "precisa": 0.21R + 0.72G + 0.07B (hecha a mano).
    """
    img = Image.open(ruta).convert("RGB")
    w, h = img.size
    pix = img.load()
    A = [[0]*w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = pix[x, y]
            # gris "preciso" a mano
            gray = clamp(0.21*r + 0.72*g + 0.07*b)
            A[y][x] = gray
    return A, w, h

def guardar_gris(A, ruta):
    """
    Guarda una matriz de grises [0..255] como PNG con PIL.
    """
    h = len(A)
    w = len(A[0])
    img = Image.new("L", (w, h))
    p = img.load()
    for y in range(h):
        for x in range(w):
            p[x, y] = clamp(A[y][x])
    img.save(ruta)


# Convolución 2D "a mano"
def get_reflect(A, x, y):
    """
    Acceso con borde por reflejo (mirror). Evita ifs en la convolución
    y produce resultados suaves en bordes.
    """
    h = len(A); w = len(A[0])
    if x < 0: x = -x - 1
    if y < 0: y = -y - 1
    if x >= w: x = w - (x - w) - 1
    if y >= h: y = h - (y - h) - 1
    return A[y][x]

def convolve2d(A, K):
    """
    Convolución discreta R = K ⊗ A (todo en float, luego recorte a [0,255]).
    K es una lista 2D de tamaño impar k×k, con ancla en el centro.
    """
    h = len(A); w = len(A[0])
    k = len(K); off = k // 2
    R = [[0.0]*w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for j in range(-off, off+1):
                for i in range(-off, off+1):
                    a = get_reflect(A, x+i, y+j)
                    acc += K[j+off][i+off] * a
            R[y][x] = acc
    return R  # en float; cada consumidor decide cómo normalizar/recortar

def escalar_y_recortar(F):
    """
    Convierte matriz float a [0..255] con recorte (sin re-normalizar).
    Útil cuando F ya está en rango (p.ej. magnitud o sharpen).
    """
    h = len(F); w = len(F[0])
    R = [[0]*w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            R[y][x] = clamp(F[y][x])
    return R

def normalizar_0_255(F):
    """
    Normaliza matriz float al rango [0..255] linealmente (útil para LoG/Laplaciana).
    """
    h = len(F); w = len(F[0])
    mn = min(min(row) for row in F)
    mx = max(max(row) for row in F)
    if mx - mn < 1e-9:
        return [[0]*w for _ in range(h)]
    R = [[0]*w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            R[y][x] = int(round(255.0 * (F[y][x] - mn) / (mx - mn)))
    return R


# Mis Kernels 3×3 solicitados

SOBEL_X = [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
]
SOBEL_Y = [
    [-1,-2,-1],
    [ 0, 0, 0],
    [ 1, 2, 1],
]
# Laplaciana (aprox. Laplas y Gausiano LoG 3x3) – 4 vecinos
LAPLACE = [
    [ 0,-1, 0],
    [-1, 4,-1],
    [ 0,-1, 0],
]

# Magnitud del gradiente

def magnitud_gradiente(Gx, Gy):
    h = len(Gx); w = len(Gx[0])
    M = [[0.0]*w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            M[y][x] = math.sqrt(Gx[y][x]**2 + Gy[y][x]**2)
    # Normalizamos a [0..255] para visualizar
    return normalizar_0_255(M)

# Perfilado del 60% (0.6)

def mask_sharpen_60():
    """
    La Máscara de perfilado equivalente a I + a*Laplaciana, con a=0.60.
    Eso da centro = 1 + 4a, y vecinos = -a, arriba abajo izquierda y derech.
    """
    a = 0.60
    c = 1.0 + 8.0*a      # 1 + 8a = 5.8
    v = -a               # -0.6
    return [
        [v, v, v],
        [v, c, v],
        [v, v, v],
    ]



def main():
    RUTA_IMG = "imagen.jpg"         
    OUTDIR   = "resultados_bordes"
    ensure_dir(OUTDIR)

    #imagen
    A, w, h = cargar_imagen_gris(RUTA_IMG)

    # Convoluciones individuales: Sobel X, Sobel Y, LoG/Laplaciana
    Gx = convolve2d(A, SOBEL_X)    
    Gy = convolve2d(A, SOBEL_Y)     
    LoG = convolve2d(A, LAPLACE) 

    # Magnitud del gradiente
    Mag = magnitud_gradiente(Gx, Gy)

    # resultado de imagenes
    #    - Para Gx y Gy es común mostrar |G|; aquí dejamos solo la magnitud final.
    #    - Para LoG normalizamos a [0..255] para apreciarlo en gris.
    guardar_gris(A, os.path.join(OUTDIR, "01_original a escala de gris.png"))
    guardar_gris(Mag, os.path.join(OUTDIR, "02_magnitud_gradiente_sobel.png"))
    """ Nota que nos dimos cuenta :
    Al normalizar directamente los valores del LoG (que son numeros positivos y negativos),
    los valores cercanos a cero se mapearon a tonos grises intermedios,
    lo que hiso que la imagen se viera gris en lugar de mostrar bordes definidos.
    Para corregirlo tomamos los valores absoluto antes de hacer la normalizar,
    de modo que solo se muestre la magnitud del cambio (borde en blanco sobre fondo negro)."""

    LoG_abs = [[abs(v) for v in fila] for fila in LoG]       # magnitud del LoG
    LoG_mag = normalizar_0_255(LoG_abs)                      # escala 0-255
    guardar_gris(LoG_mag, os.path.join(OUTDIR, "03_bordes_LoG_3x3.png"))

    # Máscara de perfilado 3×3 al 60% y aplicación por convolución
    SH = mask_sharpen_60()
    A_sh = convolve2d(A, SH)           # float
    A_sh_8u = escalar_y_recortar(A_sh) # recorte a [0..255]
    guardar_gris(A_sh_8u, os.path.join(OUTDIR, "04_perfilado_60_por_ciento.png"))


if __name__ == "__main__":
    main()
