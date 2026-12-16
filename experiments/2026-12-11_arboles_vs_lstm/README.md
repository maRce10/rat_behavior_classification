# Árboles con contexto temporal vs. LSTM v06 (11 dic 2026)

Orden: `prep.py` (features v06 + contexto, ~7 s), `hgb.py`, `lstm.py`, `score.py`, desde esta carpeta, con el Python de `CIN-2/dlc-clean`. Todo en CPU. `prep.py` genera `data.joblib` (1,2 GB): borrarlo al terminar.

- CV-rata: 5 grupos por rata, solo con los 51 videos de train. Es el criterio para elegir modelo.
- TEST16: los mismos 7469 ventanas del reporte v06. TEST17 agrega el video excluido por la tilde de "correción".
- Métricas con el suavizado de 7 ventanas de v06. Salida completa en `resultados.txt`.

## Ronda 2: una rata fuera cada vez (criterio: ratas nuevas)

`etiquetas.py` (duración y reparto de conductas), `ronda2.py` (variables de movimiento fino G y de quietud Q, suavizado HMM; ~27 min), `confirma.py` (17 videos de test con su rata excluida del train). Salida en `resultados_ronda2.txt`.

Quietud + HMM mejoró en los 51 videos de selección (F1 0,72 a 0,75) pero NO en los 17 de confirmación (0,79 en ambos). Se mantiene como referencia el modelo de la ronda 1 (variables v06 + contexto). Las variables de movimiento fino no ayudaron a Grooming.

## Ronda 3: silueta y movimiento de píxeles (definición de Resting = echada)

`silueta.py` recorta la rata alrededor del centroide DLC (cámara cenital, rata blanca) y mide forma de la silueta y movimiento de píxeles; salida en `silueta/` (1 min con 16 procesos). `ronda3.py` compara con una rata fuera (entrenando con los 68 videos). Salida en `resultados_ronda3.txt`.

- La forma de la silueta no separa Resting de Inmovilidad (AUC ~0,5): desde arriba no se ve la postura echada.
- El movimiento de píxeles sí (AUC 0,88): Resting tiene menos micromovimiento.
- 68 videos: accuracy 0,806 a 0,829, F1 0,759 a 0,767, Resting 0,87 a 0,90, peor rata 0,70 a 0,73. En los 17 de confirmación, sin cambio.

## Ronda 4: rasgos de CNN preentrenada sobre el recorte de la rata

`cnn_rasgos.py` (Python de `~/perch_work/venv`, GPU, 4 min): EfficientNetV2-S de ImageNet congelada sobre un recorte 224x224 centrado en la rata, dos corrientes (apariencia y diferencias entre fotogramas). Salida en `cnn/` (790 MB; regenerable). `ronda4.py`: PCA 32+32 y estadísticas en ventanas de 0,5/1,5/5 s, una rata fuera. Salida en `resultados_ronda4.txt`.

Primera mejora que se repite en selección y confirmación. 68 videos: F1 0,767 a 0,789, Grooming 0,55 a 0,60, Resting 0,90 a 0,92. Confirmación (17): F1 0,79 a 0,82, Grooming 0,62 a 0,72. Grooming mejora por menos falsos positivos; los episodios detectados no cambian (16 de 39). Una sola semilla.

## Acuerdo entre anotadoras (techo humano)

Anotadores: los nombres reales están en `ANOTADORES_privado.md`, solo en la copia local (no se sube).

`acuerdo.py` compara anotador 1 (las etiquetas del proyecto, archivos idénticos) con anotador 2 en los 45 clips del dataset que ambas etiquetaron. CSV copiados de Drive a `etiquetas_drive/`. Salida en `resultados_acuerdo.txt`.

A nivel ventana: acuerdo 0,87, kappa 0,82, F1 macro 0,87. F1 por clase: Desplazamiento 0,78, Grooming 0,93, Inmovilidad 0,83, Rearing 0,95, Resting 0,86. La mayor parte del desacuerdo es Resting de anotador 1 marcado Inmovilidad por anotador 2.

## Ronda 5: semillas de la CNN

`ronda5.py`, 4 semillas, una rata fuera, 68 videos (`resultados_ronda5.txt`). Ref F1 0,761–0,767; +cnn 0,782–0,791.
Diferencia (bootstrap por rata): F1 macro +0,023 [IC95 +0,005, +0,045]; exactitud +0,018 [+0,003, +0,035]; Inmovilidad +0,026 [+0,004, +0,053]; Grooming +0,065 [-0,024, +0,161]. La mejora de la CNN se confirma.

## Clips recuperados

Los 3 clips etiquetados sin video se ubicaron dentro de las sesiones completas de CINNAS (`ubicar_clips.py`, control positivo `control_ubicar.py`: 4/4 con error 0,1 s) y se recortaron a `CIN-2/videos_recuperados/` (ver su README). El de la rata 04 tiene confianza media (¿PRE o POST?).

## Ronda 6: R3D-18

`r3d_rasgos.py` → `cnn3d/` (512 por cada 4 cuadros, clip de 16 cuadros, recorte 224→112). `ronda6.py` compara +cnn vs +cnn+r3d vs +r3d (4 semillas, IC por rata). Resultados en `ronda6.log`.
Resultado: R3D-18 no aporta. +cnn+r3d vs +cnn: F1 macro -0,003 [IC95 -0,019, +0,013]; Grooming -0,005 [-0,077, +0,054]. Solo r3d en lugar de la CNN 2D empeora (-0,018). Mejor configuración vigente: v06 + contexto + silueta + CNN 2D (F1 ~0,79, rata fuera).

## Ronda 7: clips recuperados y peso de Grooming

`ronda7.py` (probabilidades crudas, 4 semillas; `CIN_EXTRA` en `common.py` agrega clips de `videos_recuperados/`) y `analiza7.py` (factor para Grooming antes del HMM, elegido de forma anidada por rata). Evaluado siempre sobre los mismos 68 videos. Salida en `resultados_ronda7.txt`.

- +clips 13 y 17: F1 macro 0,788 → 0,799; Grooming 0,60 → 0,65 (sensibilidad 0,46 → 0,54). IC95 por rata de la diferencia F1m [-0,012, +0,033], Grooming [-0,061, +0,157].
- Peso de Grooming (anidado), sin clips: F1m +0,006, Grooming 0,63. Con los clips ya no suma (0,798).
- Ninguna mejora es significativa sola; van en la dirección esperada. Clip de la rata 04 no incluido (falta confirmar PRE/POST).

## Concordancia a cuatro niveles (`niveles.py` → `resultados_niveles.txt`)
Mejor modelo (ronda 7, +clips, peso de Grooming anidado, rata fuera) vs anotador 1, y anotador 2 vs anotador 1 en los 45 clips con dos anotadores:
F1 por ventana; duración por video (sesgo, error absoluto, CCC de Lin); episodios (conteo por video con CCC; P/R/F1 de episodios
emparejados con IoU ≥ 0,5); presencia/ausencia por video (acuerdo, sensibilidad, especificidad).
Duración: el modelo está cerca de las personas (CCC 0,80–0,99). Episodios: Grooming e Inmovilidad son los más débiles (F1 0,58 y 0,55).

## Ronda 8: rasgos por zona, apilado y duración mínima (`zonas.py`, `ronda8.py`, `analiza8.py` → `resultados_ronda8.txt`)
- Ideas 1-3, `zonas/`: movimiento de píxeles y flujo óptico (Farneback) por zona (cabeza/tronco/cadera, píxel → ancla DLC más cercana), traslación, y ritmo de la cabeza (autocorrelación 2-10 Hz, fracción de potencia 2-8 Hz).
- Idea 4: un segundo modelo de árboles sobre las probabilidades de la etapa 1 en ±1,5/5/10 s.
- Idea 5: duración mínima por conducta, elegida de forma anidada para el F1 de episodios.

Resultados (rata fuera, 4 semillas, ventana / episodios):
- +Z: F1m 0,798 → 0,804 [IC dif −0,012, +0,015]; episodios 0,662 → 0,669. Mejora Desplazamiento (+0,02 ventana, +0,03 episodios) y episodios de Resting (+0,03). Grooming no mejora: el ritmo de la cabeza separa Grooming de Inmovilidad con AUC de solo 0,66.
- El apilado empeora de forma significativa (−0,031 [−0,057, −0,008]); hasta una recalibración logística simple baja de 0,79 a 0,75: la relación probabilidad → conducta cambia entre ratas.
- La duración mínima no cambia nada (±0,002).
- No se adopta nada. El límite para Grooming parece ser la cantidad de ejemplos, no los rasgos.

## Ronda 9: redes en el paso de combinación (`exporta9.py`, `ronda9.py`, `analiza9.py` → `resultados_ronda9.txt`)
Mismos rasgos que el modelo actual (H,C,P,N; 1372 por ventana), rata fuera, 4 semillas, mismo HMM con peso de Grooming anidado.
Red densa (2 capas) y red convolucional temporal (6 bloques dilatados, ~±10 s), con hiperparámetros fijos, en GPU (`~/perch_work/venv`).
- Red densa: F1m 0,798 → 0,781; red temporal: 0,771. Ninguna supera a los árboles; las dos son peores en episodios (−0,05 y −0,04).
- Promedio de probabilidades árboles + red temporal: F1m 0,808 (+0,010 [−0,015, +0,042]); Grooming 0,65 → 0,71 (+0,068 [−0,047, +0,215]);
  episodios 0,662 → 0,685 (+0,022 [−0,025, +0,064]); episodios de Resting 0,63 → 0,69. Mejor resultado hasta ahora, pero los IC incluyen el cero.
- El HMM es esencial para los episodios con cualquier modelo (sin él, F1 de episodios ~0,51-0,52).

## Ronda 10: DINOv2 como red de imagen (`dino_rasgos.py`, `ronda10.py`, `analiza10.py` → `resultados_ronda10.txt`)
DINOv2 ViT-B/14 congelada (token CLS + media de parches; 2×1536 por fotograma) en vez de EfficientNetV2-S; mismo recorte, misma PCA
(32 por corriente; `IMG=dino` en ronda4.py), mismos árboles, misma red temporal, mismo HMM. Rata fuera, 4 semillas.
- Árboles: EfficientNet 0,798 → DINOv2 0,811 (+0,014 [−0,015, +0,047]); Grooming 0,65 → 0,70; episodios 0,662 → 0,691.
  Un solo modelo con DINOv2 iguala al actual (árboles + red temporal con EfficientNet, 0,808).
- DINOv2 árboles + red temporal: 0,801 (la red temporal no suma con DINOv2).
- Los 4 modelos promediados (árboles y red temporal con cada red de imagen): 0,819, Grooming 0,72, episodios 0,705;
  vs actual +0,011 [−0,006, +0,024]. Mejor hasta ahora, IC incluye cero. Ojo: elegir la mejor de muchas configuraciones con la
  misma validación infla un poco su resultado.
**Adoptado (2026-12-12): árboles con DINOv2** como modelo actual (un solo clasificador; la red temporal no suma con DINOv2).
`niveles.py` usa este modelo por defecto (`NIVELES_MODELO=arboles_tcn` o `arboles` para los anteriores). En GPU DINOv2 procesa
~1200 fotogramas/s frente a ~1900 de EfficientNetV2.

## Ronda 11: DINOv3 y recorte rotado (`img_rasgos.py`, `ronda11.py`, `analiza11.py` → `resultados_ronda11.txt`)
Árboles como el modelo actual; solo cambia la fuente de rasgos de imagen. DINOv3 ViT-B/16 (timm `vit_base_patch16_dinov3.lvd1689m`,
CLS + media de parches); DINOv2 con el recorte rotado para que el eje Tail_base→Spine_1 apunte arriba (control del eje correcto).
- DINOv3: F1m 0,797 (−0,016 [−0,054, +0,012] vs DINOv2); Grooming 0,70 → 0,62.
- DINOv2 rotado: 0,790 (−0,024 [−0,061, −0,003], peor más allá del azar); Grooming 0,61 (−0,11 [−0,29, −0,005]).
  Probable causa: al acicalarse la rata se curva y el eje cola→lomo cambia rápido, el recorte gira y la corriente de movimiento
  registra el giro; además la orientación en la arena (p. ej. hacia la pared al hacer rearing) se pierde.
- Promedios con el rotado: ≈ igual que DINOv2 solo. No se adopta nada; el modelo actual sigue siendo árboles con DINOv2.

## Ronda 12: DINOv2 ViT-L/14 (`img_rasgos.py dinov2_l`, `ronda11.py` con IMG=dino_l, `analiza12.py` → `resultados_ronda12.txt`)
- ViT-L: F1m 0,798 (−0,015 [−0,051, +0,014] vs ViT-B); Grooming 0,62 (−0,09 [−0,28, +0,04]); exactitud 0,855.
- ViT-B + ViT-L promediados: 0,809 (≈ igual). No se adopta. Grooming oscila 0,61–0,70 entre redes de imagen con IC muy anchos:
  el 0,70 de ViT-B puede ser en parte suerte de la elección.

## Ronda 13: redes de video autosupervisadas (`vid_rasgos.py`, `ronda13.py`, `analiza13.py` → `resultados_ronda13.txt`)
Añadidas al modelo actual (árboles con DINOv2), como R3D-18 en la ronda 6: un vector cada 4 fotogramas con 16 fotogramas
centrados, recorte 224 sin rotar, congeladas; PCA 48; media y sd en 0,4, 1,5 y 5 s.
- + VideoMAE ViT-B (MCG-NJU/videomae-base): 0,810 (−0,002 [−0,036, +0,027]); Grooming igual (0,70). No aporta.
- + V-JEPA 2 ViT-L (facebook/vjepa2-vitl-fpc64-256): 0,802 (−0,011 [−0,040, +0,010]); Grooming 0,65. No aporta.
Conclusión de las rondas 9-13: ninguna red de imagen, de video ni clasificador mejora de forma clara al modelo actual;
las diferencias (±0,01-0,02) están dentro de la variación entre ratas. El límite son los datos (pocos episodios de Grooming).

## Ronda 14: ajuste anidado de hiperparámetros (`ronda14.py`, `correr_ronda14.sh`, `analiza14.py` → `resultados_ronda14.txt`)
Por cada rata fuera, búsqueda interna (4 grupos de las otras 13 ratas) entre 16 configuraciones de árboles (número de árboles y
tasa, hojas, mínimo por hoja, regularización, fracción de rasgos), 5 fuerzas del suavizado (tau) y 6 pesos de Grooming.
La primera ejecución se cortó al cerrarse la sesión con 12 ratas hechas (`ronda14_parte1.log`); sus elecciones se reutilizaron
y solo se repitieron los entrenamientos finales; ratas 37 y 38 con búsqueda completa. Cada rata se guarda en `ronda14_ratas/`.
- Las ratas eligieron configuraciones muy distintas (no hay una claramente mejor).
- Ajustado anidado: F1m 0,807 vs 0,811 con los valores fijos (−0,005 [−0,032, +0,012]); Grooming 0,67 vs 0,70. No se adopta:
  los valores fijos ya están cerca del óptimo y ajustar con 13 ratas añade ruido.
