# Práctica de OpenCV: Anonimización en Tiempo Real con `cv::resize()` y ROI (C++)

- **Universidad:** Universidad Nacional Mayor de San Marcos
- **Programa:** Doctorado en Ingeniería de Sistemas
- **Curso:** Tópicos Avanzados en Computación
- **Estudiante:** Víctor Hugo Bustamante Olivera

---

## 1. Descripción de la tarea

Siguiendo las instrucciones de clase sobre los conceptos de **redimensionamiento (`resize`)** y **Región de Interés (`ROI`)**, este programa implementa un sistema de **anonimización en tiempo real** sobre el video capturado desde una cámara web en **C++17 y OpenCV 4**.

Cumpliendo estrictamente la restricción indicada por el profesor, **la anonimización (pixelado o disminución de nitidez) se realiza utilizando únicamente la función `cv::resize()` y el concepto de ROI**, sin emplear filtros de suavizado como `GaussianBlur`, `blur` ni `medianBlur`.

El programa replica paso a paso el ejercicio de programación presentado en la diapositiva de clase y exhibe **4 ventanas simultáneas en tiempo real** organizadas en una cuadrícula `2 × 2`:

1. **Fotograma Original (`640 × 480`):** señal capturada desde la cámara web y redimensionada a `(640, 480)` píxeles.
2. **Fotograma Completo Anonimizado:** toda la escena reducida y vuelta a ampliar con `cv::resize()`.
3. **Solo ROI Anonimizado:** el fondo se mantiene nítido y **únicamente la región ROI elegida** se pixela o desenfoca (ocultando el rostro u objeto en esa zona).
4. **Fondo Anonimizado (ROI Nítido):** el fondo pierde nitidez o se pixela mientras **el contenido dentro del ROI se conserva intacto** (efecto similar a la privacidad de fondo en videollamadas).

---

## 2. Fundamento técnico: cómo anonimizar solo con `cv::resize()` y ROI

### 2.1. Pérdida controlada de nitidez mediante doble `cv::resize()`
Tal como se analizó en clase, **ampliar una imagen no agrega información nueva; solo interpola los píxeles disponibles**. Aprovechamos este principio en dos pasos consecutivos con `cv::resize()`:

1. **Reducción de resolución (`cv::INTER_AREA`):** se reduce la imagen o el ROI dividiendo su ancho y alto por un factor entero (por defecto `16`). `cv::INTER_AREA` promedia las áreas de píxeles, eliminando de forma irreversible los detalles finos y evitando *aliasing*.
2. **Re-escalado al tamaño original:** se vuelve a llevar la subimagen reducida a sus dimensiones originales eligiendo el método de interpolación según el efecto buscado:
   - **`cv::INTER_NEAREST` (Modo Pixelado):** copia el vecino más cercano, transformando cada píxel reducido en un bloque cuadrado visible (*efecto mosaico / pixelado*).
   - **`cv::INTER_LINEAR` (Modo Desenfocado):** aplica interpolación bilineal entre los pocos píxeles sobrevivientes, produciendo un *desenfoque suave* (pérdida de nitidez).

### 2.2. Combinación con ROI (`cv::Rect` + vista de `cv::Mat`)
En OpenCV (C++), indexar una matriz con un rectángulo `matImagen(rectRegionInteres)` devuelve una **vista** que comparte memoria con la matriz original:

- **Para anonimizar solo el ROI:**
  1. Se clona el fotograma original (`matFotogramaOriginal.clone()`) para no alterar la imagen base.
  2. Se obtiene la vista del ROI `matVistaRoiDestino = matRoiAnonimizado(rectRegionInteres)`.
  3. Se aplica el doble `cv::resize()` sobre esa submatriz y se copia el resultado de vuelta con `copyTo(matVistaRoiDestino)`.
- **Para anonimizar el fondo sin afectar el ROI:**
  1. Se parte de una copia del fotograma completo anonimizado (`matFotogramaCompletoAnon.clone()`).
  2. Se copia el ROI original nítido (`matFotogramaOriginal(rectRegionInteres)`) directamente encima del mismo rectángulo en la copia anonimizada.

Además, se valida siempre la intersección `rectCandidato & cv::Rect(0, 0, iAncho, iAlto)` para garantizar que el ROI nunca exceda los límites de la matriz `(640, 480)`.

---

## 3. Estructura del proyecto

```text
anon/
├── .gitignore               # Ignora build/ y artefactos temporales de compilación
├── CMakeLists.txt           # Configuración de compilación con CMake (C++17 + OpenCV 4)
├── Makefile                 # Atajo alternativo con g++ y pkg-config
├── README.md                # Documentación del proyecto
├── resultados/              # Carpeta donde se guardan las capturas al presionar 'g'
│   └── .gitkeep
└── src/
    └── main.cpp             # Código fuente principal comentado paso a paso
```

---

## 4. Convención de nomenclatura (notación húngara en español)

Todas las variables, parámetros, estructuras y funciones de [`src/main.cpp`](src/main.cpp) siguen notación húngara en español:

| Prefijo | Tipo de dato / elemento | Ejemplos en el código |
| :--- | :--- | :--- |
| `mat` | `cv::Mat` (imagen o vista ROI) | `matFotogramaOriginal`, `matRoiAnonimizado`, `matImagenPequena` |
| `cap` | `cv::VideoCapture` (cámara web) | `capCamara` |
| `rect` | `cv::Rect` (caja delimitadora ROI) | `rectRegionInteres`, `rectRoiPorDefecto`, `rectLimitesImagen` |
| `sz` | `cv::Size` (dimensiones ancho × alto) | `szResolucionTrabajo`, `szDimensionesReducidas` |
| `str` | `std::string` (cadena de texto) | `strTituloOriginal`, `strNombreModo`, `strCarpetaSalida` |
| `st` | `struct` (estructura de datos) | `stParametrosPrograma` |
| `obj` | Objeto auxiliar | `objFlujoPrefijo` |
| `i` | `int` (número entero) | `iAnchoTrabajo`, `iFactorReduccion`, `iMetodoAmpliacion` |
| `b` | `bool` (valor lógico) | `bUsarPixelado`, `bEjecutando`, `bCapturaExitosa` |
| `p` | Puntero | `pArgumentos` |
| `v` | Función `void` | `vConfigurarVentanas`, `vGuardarCapturas`, `vMostrarEstadoConsola` |

---

## 5. Requisitos y entorno probado

| Componente | Versión probada |
| :--- | :--- |
| Sistema Operativo | Zorin OS 18.2 (base Ubuntu 24.04) |
| Compilador C++ | `g++` 13.3.0 (estándar `C++17`) |
| CMake | 3.28.3 |
| GNU Make | 4.3 |
| OpenCV (C++) | **4.6.0** (`libopencv-dev` / `opencv4`) |

### Instalación de dependencias (Ubuntu / Zorin OS / Debian)

```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config libopencv-dev
```

Verificación rápida de OpenCV:

```bash
pkg-config --modversion opencv4
```

---

## 6. Compilación y ejecución

Ubicado dentro de la carpeta `anon/`:

### Opción A — Compilar con CMake (recomendada)

```bash
cmake -S . -B build
cmake --build build
```

### Opción B — Compilar con `make` (`g++` + `pkg-config`)

```bash
make
```

### Ejecutar con la cámara web en tiempo real

```bash
./build/anonimizacion_roi
```

O con el atajo de `Makefile`:

```bash
make run
```

### Opciones adicionales de línea de comandos

```bash
./build/anonimizacion_roi --help
```

| Bandera | Descripción |
| :--- | :--- |
| `--camara <id>` | Selecciona otro índice de webcam (por defecto `0`, equivalente a `/dev/video0`). |
| `--factor <valor>` | Define el factor de reducción inicial entre `4` y `40` (por defecto `16`). |
| `--desenfocar` | Inicia en modo desenfocado (`cv::INTER_LINEAR`) en lugar de pixelado (`cv::INTER_NEAREST`). |
| `--imagen <ruta>` | Permite probar el algoritmo sobre una imagen fija en lugar de la webcam. |
| `--sin-ventana` | Captura un fotograma, guarda las 4 vistas en `resultados/` y finaliza sin abrir GUI. |

---

## 7. Controles interactivos en tiempo real

Con cualquiera de las ventanas de OpenCV activa, puedes ajustar la anonimización en vivo:

| Tecla | Acción |
| :---: | :--- |
| **`m`** | Alterna entre **Pixelado** (`cv::INTER_NEAREST`) y **Desenfocado** (`cv::INTER_LINEAR`). |
| **`+` / `-`** | Aumenta o disminuye la intensidad de anonimización (factor de reducción `1/4` a `1/40`). |
| **`r`** | Abre el selector interactivo (`cv::selectROI`) para dibujar un nuevo ROI con el ratón. |
| **`o`** | Restaura el ROI centrado por defecto (`x=200, y=110, ancho=240, alto=260`). |
| **`g`** | Guarda en `resultados/` las 4 imágenes PNG correspondientes a la escena actual. |
| **`q`** o **`ESC`** | Cierra las ventanas, libera la cámara web y finaliza el programa. |
