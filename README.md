# Analizador de geometrías en imágenes (Python)

Script principal: `analyze_geometria.py`

## ¿Qué hace?
- Lee una foto (o un lote de fotos) desde la misma carpeta del script o una ruta indicada.
- Extrae metadatos de imagen (dimensiones, canales, tipo de dato).
- Detecta formas geométricas (círculos, elipses, triángulos, cuadrados, rectángulos, polígonos e irregulares).
- Detecta círculos también por Hough para reforzar resultados.
- Calcula grupos de concentricidad y variación de centros.
- Guarda una imagen anotada + JSON con posiciones de puntos clave y métricas.

## Dependencias
```bash
pip install numpy opencv-python
```

## Uso
Analizar todas las imágenes de la carpeta actual:
```bash
python analyze_geometria.py
```

Analizar una sola imagen:
```bash
python analyze_geometria.py --input ./mi_foto.png --output ./salida
```

## Salidas
En la carpeta de salida (por defecto `resultados_geometria/`):
- `*_annotated.png`: imagen marcada por tipo de geometría.
- `*_analysis.json`: métricas detalladas por forma y círculos.
- `resumen_lote.json`: resumen cuando se procesan varias imágenes.
