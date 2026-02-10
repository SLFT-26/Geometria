#!/usr/bin/env python3
"""
Analizador geométrico de imágenes para estudios de concentricidad y patrones.

- Busca imágenes en la misma carpeta del script (o ruta indicada).
- Detecta geometrías básicas y complejas usando contornos y círculos de Hough.
- Calcula métricas por figura (área, perímetro, centro, bounding box, etc.).
- Estima variación de concentricidad agrupando círculos con centros cercanos.
- Genera:
  - imagen anotada con colores por tipo de figura,
  - JSON con metadatos, detecciones y métricas.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}

# BGR para OpenCV
COLOR_BY_SHAPE = {
    "circulo": (0, 255, 255),
    "elipse": (0, 165, 255),
    "triangulo": (0, 255, 0),
    "cuadrado": (255, 0, 0),
    "rectangulo": (255, 100, 0),
    "poligono": (255, 0, 255),
    "irregular": (180, 180, 180),
}


@dataclass
class ShapeDetection:
    shape_type: str
    contour_area: float
    perimeter: float
    circularity: float
    centroid: Tuple[float, float]
    bounding_box: Tuple[int, int, int, int]
    approx_vertices: int
    confidence: float
    keypoints: Dict[str, Tuple[float, float]]


@dataclass
class CircleDetection:
    center: Tuple[float, float]
    radius: float
    source: str  # "hough" o "contour"


@dataclass
class ConcentricityGroup:
    group_id: int
    center_estimate: Tuple[float, float]
    circle_count: int
    radii: List[float]
    center_deviation_mean_px: float
    center_deviation_max_px: float



def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")
    return image



def preprocess_for_edges(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(denoised, 50, 150)
    return gray, edges



def classify_polygon(approx_vertices: int, bounding_box: Tuple[int, int, int, int]) -> str:
    x, y, w, h = bounding_box
    if approx_vertices == 3:
        return "triangulo"
    if approx_vertices == 4:
        aspect_ratio = w / h if h else 0
        if 0.9 <= aspect_ratio <= 1.1:
            return "cuadrado"
        return "rectangulo"
    if 5 <= approx_vertices <= 10:
        return "poligono"
    return "irregular"



def contour_to_shape(contour: np.ndarray) -> Optional[ShapeDetection]:
    area = cv2.contourArea(contour)
    if area < 80:
        return None

    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    x, y, w, h = cv2.boundingRect(contour)

    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        centroid = (x + w / 2.0, y + h / 2.0)
    else:
        centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])

    shape_type = classify_polygon(len(approx), (x, y, w, h))
    confidence = 0.65
    keypoints = {
        "centro": centroid,
        "bbox_top_left": (float(x), float(y)),
        "bbox_bottom_right": (float(x + w), float(y + h)),
    }

    # Si es muy circular, re-clasificamos como círculo/elipse
    if circularity > 0.80:
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (cx, cy), (major_axis, minor_axis), _ = ellipse
            axis_ratio = min(major_axis, minor_axis) / max(major_axis, minor_axis)
            if axis_ratio > 0.92:
                shape_type = "circulo"
                confidence = 0.90
            else:
                shape_type = "elipse"
                confidence = 0.85
            keypoints.update(
                {
                    "ellipse_center": (float(cx), float(cy)),
                    "ellipse_major_axis": (float(major_axis), 0.0),
                    "ellipse_minor_axis": (float(minor_axis), 0.0),
                }
            )
        else:
            shape_type = "circulo"
            confidence = 0.80

    return ShapeDetection(
        shape_type=shape_type,
        contour_area=float(area),
        perimeter=float(perimeter),
        circularity=float(circularity),
        centroid=(float(centroid[0]), float(centroid[1])),
        bounding_box=(int(x), int(y), int(w), int(h)),
        approx_vertices=int(len(approx)),
        confidence=float(confidence),
        keypoints=keypoints,
    )



def detect_shapes(image: np.ndarray) -> Tuple[List[ShapeDetection], np.ndarray]:
    gray, edges = preprocess_for_edges(image)

    # Cerramos bordes para mejorar detección de contornos complejos
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    shapes: List[ShapeDetection] = []

    for contour in contours:
        shape = contour_to_shape(contour)
        if shape:
            shapes.append(shape)

    return shapes, gray



def detect_circles_hough(gray: np.ndarray) -> List[CircleDetection]:
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=20,
        param1=120,
        param2=25,
        minRadius=5,
        maxRadius=0,
    )
    detected: List[CircleDetection] = []
    if circles is not None:
        circles = np.round(circles[0, :], 2)
        for x, y, r in circles:
            detected.append(
                CircleDetection(center=(float(x), float(y)), radius=float(r), source="hough")
            )
    return detected



def circles_from_shapes(shapes: Sequence[ShapeDetection]) -> List[CircleDetection]:
    circles: List[CircleDetection] = []
    for shape in shapes:
        if shape.shape_type in {"circulo", "elipse"}:
            x, y, w, h = shape.bounding_box
            estimated_radius = (w + h) / 4.0
            circles.append(
                CircleDetection(
                    center=(float(shape.centroid[0]), float(shape.centroid[1])),
                    radius=float(estimated_radius),
                    source="contour",
                )
            )
    return circles



def merge_close_circles(circles: Sequence[CircleDetection], merge_dist_px: float = 6.0) -> List[CircleDetection]:
    merged: List[CircleDetection] = []
    for c in circles:
        found = False
        for idx, m in enumerate(merged):
            d = math.dist(c.center, m.center)
            if d <= merge_dist_px and abs(c.radius - m.radius) <= merge_dist_px:
                new_center = ((c.center[0] + m.center[0]) / 2.0, (c.center[1] + m.center[1]) / 2.0)
                new_radius = (c.radius + m.radius) / 2.0
                merged[idx] = CircleDetection(center=new_center, radius=new_radius, source="fusion")
                found = True
                break
        if not found:
            merged.append(c)
    return merged



def compute_concentricity(circles: Sequence[CircleDetection], center_tolerance_px: float = 10.0) -> List[ConcentricityGroup]:
    if not circles:
        return []

    groups: List[List[CircleDetection]] = []

    for circle in sorted(circles, key=lambda c: c.radius):
        assigned = False
        for group in groups:
            centers = np.array([g.center for g in group], dtype=np.float32)
            center_estimate = centers.mean(axis=0)
            if math.dist(circle.center, (float(center_estimate[0]), float(center_estimate[1]))) <= center_tolerance_px:
                group.append(circle)
                assigned = True
                break
        if not assigned:
            groups.append([circle])

    results: List[ConcentricityGroup] = []
    for gid, group in enumerate(groups, start=1):
        centers = np.array([g.center for g in group], dtype=np.float32)
        center_estimate = centers.mean(axis=0)
        center_est_tuple = (float(center_estimate[0]), float(center_estimate[1]))
        deviations = [math.dist(c.center, center_est_tuple) for c in group]
        results.append(
            ConcentricityGroup(
                group_id=gid,
                center_estimate=center_est_tuple,
                circle_count=len(group),
                radii=[float(c.radius) for c in sorted(group, key=lambda x: x.radius)],
                center_deviation_mean_px=float(np.mean(deviations) if deviations else 0.0),
                center_deviation_max_px=float(np.max(deviations) if deviations else 0.0),
            )
        )

    return results



def annotate_image(image: np.ndarray, shapes: Sequence[ShapeDetection], circles: Sequence[CircleDetection]) -> np.ndarray:
    annotated = image.copy()

    for shape in shapes:
        x, y, w, h = shape.bounding_box
        color = COLOR_BY_SHAPE.get(shape.shape_type, (200, 200, 200))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cx, cy = int(shape.centroid[0]), int(shape.centroid[1])
        cv2.circle(annotated, (cx, cy), 3, color, -1)
        label = f"{shape.shape_type} ({shape.confidence:.2f})"
        cv2.putText(annotated, label, (x, max(18, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    for circle in circles:
        cx, cy = int(circle.center[0]), int(circle.center[1])
        radius = max(1, int(circle.radius))
        cv2.circle(annotated, (cx, cy), radius, (0, 0, 255), 1)

    return annotated



def image_metadata(image: np.ndarray, path: Path) -> Dict[str, object]:
    h, w = image.shape[:2]
    return {
        "file": path.name,
        "path": str(path),
        "dimensions_px": {"width": int(w), "height": int(h)},
        "channels": int(image.shape[2]) if len(image.shape) == 3 else 1,
        "dtype": str(image.dtype),
        "scale_hint": "No hay escala física calibrada. Si conoces px/mm, agrega una conversión posterior.",
    }



def analyze_image(image_path: Path, output_dir: Path) -> Dict[str, object]:
    image = load_image(image_path)
    metadata = image_metadata(image, image_path)

    shapes, gray = detect_shapes(image)
    circles_hough = detect_circles_hough(gray)
    circles_contour = circles_from_shapes(shapes)
    circles = merge_close_circles([*circles_hough, *circles_contour])

    concentricity = compute_concentricity(circles)
    annotated = annotate_image(image, shapes, circles)

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / f"{image_path.stem}_annotated.png"
    json_path = output_dir / f"{image_path.stem}_analysis.json"

    cv2.imwrite(str(annotated_path), annotated)

    result = {
        "metadata": metadata,
        "shape_counts": {
            key: sum(1 for s in shapes if s.shape_type == key)
            for key in {s.shape_type for s in shapes}
        },
        "shapes": [asdict(s) for s in shapes],
        "circles": [asdict(c) for c in circles],
        "concentricity_groups": [asdict(g) for g in concentricity],
        "outputs": {
            "annotated_image": str(annotated_path),
            "analysis_json": str(json_path),
        },
    }

    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result



def list_images(input_dir: Path) -> List[Path]:
    return sorted([p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()])



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analiza geometrías (círculos, cuadrados, polígonos, etc.) y concentricidad en imágenes."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=".",
        help="Imagen a analizar o carpeta con imágenes. Por defecto, la carpeta del script actual.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="resultados_geometria",
        help="Carpeta de salida para JSON e imagen anotada.",
    )
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()

    if input_path.is_file():
        targets = [input_path]
    elif input_path.is_dir():
        targets = list_images(input_path)
    else:
        raise SystemExit(f"Ruta de entrada inválida: {input_path}")

    if not targets:
        raise SystemExit("No se encontraron imágenes para analizar.")

    all_results = []
    for img in targets:
        print(f"Analizando: {img.name}")
        result = analyze_image(img, output_dir)
        all_results.append(result)
        print(f"  -> JSON: {result['outputs']['analysis_json']}")
        print(f"  -> Imagen anotada: {result['outputs']['annotated_image']}")

    summary_path = output_dir / "resumen_lote.json"
    summary_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen de lote guardado en: {summary_path}")


if __name__ == "__main__":
    main()
