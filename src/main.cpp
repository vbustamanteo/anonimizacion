/**
 * @file main.cpp
 * @brief Anonimización en tiempo real desde webcam usando exclusivamente ROI y cv::resize() en C++ y OpenCV.
 *
 * Basado en las instrucciones de clase (Clase TAC 10 - OpenCV: Resize y Region of Interest):
 *   1. Capturar video en tiempo real desde la cámara web.
 *   2. Redimensionar cada fotograma a (640, 480) píxeles con cv::resize().
 *   3. Definir una Región de Interés (ROI) rectangular (por defecto centrada, o elegida con el ratón).
 *   4. Anonimizar (pixelar o desenfocar/disminuir nitidez) el área del ROI usando únicamente cv::resize().
 *   5. Anonimizar el fondo de la imagen manteniendo nítido el ROI (efecto privacidad / videollamada).
 *
 * Restricción estricta de la tarea:
 *   Para el efecto de anonimización (pixelado o desenfoque) NO se emplean filtros como
 *   GaussianBlur, blur ni medianBlur; se utilizan exclusivamente cv::resize() y el concepto de ROI.
 *   - Reducción con cv::INTER_AREA (promedia áreas y elimina detalle fino sin aliasing).
 *   - Ampliación con cv::INTER_NEAREST (genera efecto cuadriculado / pixelado).
 *   - Ampliación con cv::INTER_LINEAR (genera efecto desenfocado / pérdida suave de nitidez).
 *
 * Convención de nomenclatura: Notación húngara con identificadores en español.
 *   - mat  : cv::Mat (matriz de imagen o vista ROI)
 *   - cap  : cv::VideoCapture (objeto de captura de video / webcam)
 *   - rect : cv::Rect (caja delimitadora rectangular de un ROI)
 *   - sz   : cv::Size (dimensiones ancho x alto)
 *   - str  : std::string (cadena de texto)
 *   - st   : struct (estructura de configuración)
 *   - obj  : objeto auxiliar (ej. std::ostringstream)
 *   - i    : int (número entero)
 *   - b    : bool (valor lógico verdadero/falso)
 *   - p    : puntero
 *   - v    : función sin valor de retorno (void)
 */

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

// ============================================================================
// Constantes globales del programa (con notación húngara)
// ============================================================================
constexpr int iANCHO_TRABAJO          = 640;  // Ancho solicitado por el profesor (640 px)
constexpr int iALTO_TRABAJO           = 480;  // Alto solicitado por el profesor (480 px)
constexpr int iFACTOR_MINIMO          = 4;    // Mínimo factor de reducción (menor anonimización)
constexpr int iFACTOR_MAXIMO          = 40;   // Máximo factor de reducción (mayor anonimización)
constexpr int iFACTOR_INICIAL         = 16;   // Factor inicial equilibrado para pixelado/desenfoque
constexpr int iPASO_FACTOR            = 2;    // Incremento/decremento al pulsar '+' o '-'
constexpr int iTAMANO_MINIMO_ROI      = 20;   // Tamaño mínimo permitido (en píxeles) para el ROI
constexpr int iTECLA_ESCAPE           = 27;   // Código ASCII de la tecla ESC

/**
 * @brief Estructura que agrupa los parámetros de ejecución leídos desde la línea de comandos.
 */
struct stParametrosPrograma {
    int iIndiceCamara        = 0;             // Índice del dispositivo de cámara web (por defecto /dev/video0)
    int iFactorReduccion     = iFACTOR_INICIAL; // Factor de reducción para cv::resize()
    bool bUsarPixelado       = true;          // true = INTER_NEAREST (pixelado), false = INTER_LINEAR (desenfocado)
    bool bUsarImagenPrueba   = false;         // true = procesa una imagen estática en lugar de webcam (modo prueba)
    bool bModoSinVentana     = false;         // true = guarda resultados en disco sin abrir interfaz gráfica
    std::string strRutaImagen;                // Ruta opcional a una imagen estática de prueba
    std::string strCarpetaSalida = "resultados"; // Carpeta donde se guardan las capturas
};

/**
 * @brief Aplica anonimización (pixelado o desenfoque) usando ÚNICAMENTE cv::resize().
 *
 * Fundamento teórico visto en clase:
 *   1. Al reducir drásticamente una imagen con cv::resize(..., cv::INTER_AREA), múltiples píxeles
 *      originales se promedian en uno solo, descartando de forma irreversible los detalles finos.
 *   2. Al volver a ampliar al tamaño original con cv::resize(), OpenCV NO recupera la información
 *      perdida (como indicó el profesor: "ampliar no agrega información, solo interpola"):
 *        - Con cv::INTER_NEAREST cada píxel reducido se replica como un bloque nítido (pixelado).
 *        - Con cv::INTER_LINEAR se interpolan transiciones suaves entre bloques (desenfoque).
 *
 * @param matImagenEntrada   Imagen o submatriz ROI original que se desea anonimizar.
 * @param iFactorReduccion   Divisor entero de resolución (mayor valor = menor nitidez / bloques más grandes).
 * @param iMetodoAmpliacion  Bandera de interpolación de OpenCV (cv::INTER_NEAREST o cv::INTER_LINEAR).
 * @return cv::Mat           Nueva matriz con las mismas dimensiones que la entrada, pero anonimizada.
 */
cv::Mat matAnonimizarConResize(
    const cv::Mat& matImagenEntrada,
    int iFactorReduccion,
    int iMetodoAmpliacion
) {
    // Asegurar que el factor sea al menos 1 y que las dimensiones reducidas sean >= 1 píxel
    const int iFactorSeguro  = std::max(1, iFactorReduccion);
    const int iAnchoReducido = std::max(1, matImagenEntrada.cols / iFactorSeguro);
    const int iAltoReducido  = std::max(1, matImagenEntrada.rows / iFactorSeguro);
    const cv::Size szDimensionesReducidas(iAnchoReducido, iAltoReducido);

    // Paso 1: Reducir la resolución con INTER_AREA (mejor método para reducir sin aliasing)
    cv::Mat matImagenPequena;
    cv::resize(
        matImagenEntrada,
        matImagenPequena,
        szDimensionesReducidas,
        0.0,
        0.0,
        cv::INTER_AREA
    );

    // Paso 2: Ampliar nuevamente al tamaño exacto de entrada usando el método elegido
    cv::Mat matImagenAnonimizada;
    cv::resize(
        matImagenPequena,
        matImagenAnonimizada,
        matImagenEntrada.size(),
        0.0,
        0.0,
        iMetodoAmpliacion
    );

    return matImagenAnonimizada;
}

/**
 * @brief Valida y ajusta un rectángulo ROI para garantizar que permanezca dentro de la imagen.
 *
 * En clase se remarcó el cuidado con los límites del ROI: en C++ (cv::Mat), intentar acceder
 * a un cv::Rect fuera de las dimensiones de la matriz lanza una excepción cv::Exception.
 *
 * @param rectCandidato      Rectángulo ROI propuesto por el usuario o por configuración inicial.
 * @param iAnchoImagen       Ancho total de la imagen de trabajo (640 px).
 * @param iAltoImagen        Alto total de la imagen de trabajo (480 px).
 * @param rectRespaldo       ROI válido de respaldo en caso de que el candidato sea demasiado pequeño.
 * @return cv::Rect          Rectángulo ROI seguro y completamente contenido dentro de la imagen.
 */
cv::Rect rectValidarRoi(
    const cv::Rect& rectCandidato,
    int iAnchoImagen,
    int iAltoImagen,
    const cv::Rect& rectRespaldo
) {
    // Intersección geométrica entre el ROI candidato y los límites completos de la imagen
    const cv::Rect rectLimitesImagen(0, 0, iAnchoImagen, iAltoImagen);
    const cv::Rect rectRecortado = rectCandidato & rectLimitesImagen;

    // Si el ROI resultante es nulo o menor al mínimo permitido, mantener el ROI de respaldo
    if (rectRecortado.width < iTAMANO_MINIMO_ROI || rectRecortado.height < iTAMANO_MINIMO_ROI) {
        return rectRespaldo;
    }

    return rectRecortado;
}

/**
 * @brief Configura y posiciona las 4 ventanas de visualización en una cuadrícula 2x2 ordenada.
 *
 * Replica exactamente las 4 vistas mostradas en la diapositiva de clase:
 *   - Superior izquierda : Fotograma original (640x480)
 *   - Superior derecha   : Fotograma completo anonimizado
 *   - Inferior izquierda : Solo el ROI anonimizado (fondo nítido)
 *   - Inferior derecha   : Solo el fondo anonimizado (ROI nítido)
 *
 * @param strTituloOriginal      Título de la ventana 1.
 * @param strTituloCompletoAnon  Título de la ventana 2.
 * @param strTituloRoiAnon       Título de la ventana 3.
 * @param strTituloFondoAnon     Título de la ventana 4.
 */
void vConfigurarVentanas(
    const std::string& strTituloOriginal,
    const std::string& strTituloCompletoAnon,
    const std::string& strTituloRoiAnon,
    const std::string& strTituloFondoAnon
) {
    // Dimensiones cómodas de ventana para visualizar las 4 vistas a la vez en pantalla
    const int iAnchoVentana = 560;
    const int iAltoVentana  = 420;

    cv::namedWindow(strTituloOriginal, cv::WINDOW_NORMAL);
    cv::namedWindow(strTituloCompletoAnon, cv::WINDOW_NORMAL);
    cv::namedWindow(strTituloRoiAnon, cv::WINDOW_NORMAL);
    cv::namedWindow(strTituloFondoAnon, cv::WINDOW_NORMAL);

    cv::resizeWindow(strTituloOriginal, iAnchoVentana, iAltoVentana);
    cv::resizeWindow(strTituloCompletoAnon, iAnchoVentana, iAltoVentana);
    cv::resizeWindow(strTituloRoiAnon, iAnchoVentana, iAltoVentana);
    cv::resizeWindow(strTituloFondoAnon, iAnchoVentana, iAltoVentana);

    // Distribución en cuadrícula 2x2
    cv::moveWindow(strTituloOriginal, 30, 30);
    cv::moveWindow(strTituloCompletoAnon, 610, 30);
    cv::moveWindow(strTituloRoiAnon, 30, 490);
    cv::moveWindow(strTituloFondoAnon, 610, 490);
}

/**
 * @brief Guarda en disco las 4 vistas actuales en formato PNG dentro de la carpeta de resultados.
 *
 * @param strCarpetaSalida       Directorio destino donde se escribirán los archivos PNG.
 * @param iNumeroCaptura         Número secuencial de captura para no sobrescribir archivos previos.
 * @param strPrefijoModo         Etiqueta del modo activo ("pixelado" o "desenfocado").
 * @param matFotogramaOriginal   Fotograma original redimensionado a 640x480.
 * @param matCompletoAnon        Fotograma completo anonimizado.
 * @param matRoiAnon             Fotograma con solo el ROI anonimizado.
 * @param matFondoAnon           Fotograma con el fondo anonimizado y el ROI nítido.
 */
void vGuardarCapturas(
    const std::string& strCarpetaSalida,
    int iNumeroCaptura,
    const std::string& strPrefijoModo,
    const cv::Mat& matFotogramaOriginal,
    const cv::Mat& matCompletoAnon,
    const cv::Mat& matRoiAnon,
    const cv::Mat& matFondoAnon
) {
    // Crear la carpeta de resultados si aún no existe
    fs::create_directories(strCarpetaSalida);

    // Formatear un prefijo numérico limpio (ej. captura_01_pixelado)
    std::ostringstream objFlujoPrefijo;
    objFlujoPrefijo << strCarpetaSalida << "/captura_"
                    << std::setw(2) << std::setfill('0') << iNumeroCaptura
                    << "_" << strPrefijoModo;
    const std::string strBaseArchivo = objFlujoPrefijo.str();

    const std::string strRutaOriginal = strBaseArchivo + "_1_original.png";
    const std::string strRutaCompleto = strBaseArchivo + "_2_completo_anonimizado.png";
    const std::string strRutaRoi      = strBaseArchivo + "_3_roi_anonimizado.png";
    const std::string strRutaFondo    = strBaseArchivo + "_4_fondo_anonimizado.png";

    const bool bOkOriginal = cv::imwrite(strRutaOriginal, matFotogramaOriginal);
    const bool bOkCompleto = cv::imwrite(strRutaCompleto, matCompletoAnon);
    const bool bOkRoi      = cv::imwrite(strRutaRoi, matRoiAnon);
    const bool bOkFondo    = cv::imwrite(strRutaFondo, matFondoAnon);

    if (bOkOriginal && bOkCompleto && bOkRoi && bOkFondo) {
        std::cout << "[Captura #" << iNumeroCaptura << "] Imágenes guardadas correctamente en '"
                  << strCarpetaSalida << "/':\n"
                  << "  - " << strRutaOriginal << "\n"
                  << "  - " << strRutaCompleto << "\n"
                  << "  - " << strRutaRoi << "\n"
                  << "  - " << strRutaFondo << std::endl;
    } else {
        std::cerr << "[Advertencia] No se pudieron guardar todas las imágenes en '"
                  << strCarpetaSalida << "/'." << std::endl;
    }
}

/**
 * @brief Imprime en consola las instrucciones de teclas interactivas y el estado actual.
 *
 * @param rectRegionInteres  Rectángulo ROI actualmente activo.
 * @param iFactorReduccion   Factor actual de reducción en cv::resize().
 * @param bUsarPixelado      true si está activo INTER_NEAREST, false si está activo INTER_LINEAR.
 */
void vMostrarEstadoConsola(
    const cv::Rect& rectRegionInteres,
    int iFactorReduccion,
    bool bUsarPixelado
) {
    const std::string strNombreModo = bUsarPixelado
        ? "PIXELADO (cv::INTER_NEAREST)"
        : "DESENFOCADO (cv::INTER_LINEAR)";

    std::cout << "  -> Modo: " << strNombreModo
              << " | Factor de reducción: 1/" << iFactorReduccion
              << " | ROI: [x=" << rectRegionInteres.x
              << ", y=" << rectRegionInteres.y
              << ", ancho=" << rectRegionInteres.width
              << ", alto=" << rectRegionInteres.height << "]" << std::endl;
}

/**
 * @brief Muestra en consola el menú de controles disponibles durante la ejecución.
 */
void vMostrarControlesConsola() {
    std::cout << "=====================================================================\n"
              << "  ANONIMIZACIÓN EN TIEMPO REAL CON OPENCV (SOLO ROI Y cv::resize)   \n"
              << "=====================================================================\n"
              << "  Resolución de trabajo : " << iANCHO_TRABAJO << " x " << iALTO_TRABAJO << " px\n"
              << "  Controles por teclado (con alguna ventana de OpenCV activa):\n"
              << "    [m]     Cambiar modo: Pixelado (INTER_NEAREST) / Desenfocado (INTER_LINEAR)\n"
              << "    [+] [-] Aumentar o disminuir nivel de anonimización (factor de reducción)\n"
              << "    [r]     Redefinir el ROI manualmente con el ratón (cv::selectROI)\n"
              << "    [o]     Restaurar el ROI centrado por defecto\n"
              << "    [g]     Guardar capturas PNG de las 4 vistas en 'resultados/'\n"
              << "    [q/ESC] Salir del programa\n"
              << "---------------------------------------------------------------------" << std::endl;
}

/**
 * @brief Interpreta los argumentos opcionales recibidos desde la línea de comandos.
 *
 * @param iTotalArgumentos   Cantidad de argumentos (argc).
 * @param pArgumentos        Arreglo de cadenas de argumentos (argv).
 * @param stParametros       Estructura de salida donde se almacenan las opciones elegidas.
 * @return bool              true si los argumentos son válidos; false si hubo error o se pidió ayuda.
 */
bool bParsearArgumentos(
    int iTotalArgumentos,
    char* pArgumentos[],
    stParametrosPrograma& stParametros
) {
    for (int iIndice = 1; iIndice < iTotalArgumentos; ++iIndice) {
        const std::string strArgumento = pArgumentos[iIndice];

        if (strArgumento == "--help" || strArgumento == "-h") {
            std::cout << "Uso: " << pArgumentos[0] << " [opciones]\n"
                      << "Opciones:\n"
                      << "  --camara <id>       Índice de cámara web (por defecto: 0)\n"
                      << "  --factor <valor>    Factor de reducción inicial entre "
                      << iFACTOR_MINIMO << " y " << iFACTOR_MAXIMO << " (por defecto: " << iFACTOR_INICIAL << ")\n"
                      << "  --desenfocar        Iniciar en modo desenfocado (INTER_LINEAR) en lugar de pixelado\n"
                      << "  --imagen <ruta>     Ejecutar en modo prueba usando una imagen estática en lugar de webcam\n"
                      << "  --sin-ventana       Capturar un fotograma, guardar las 4 vistas en 'resultados/' y salir\n"
                      << "  -h, --help          Mostrar esta ayuda\n";
            return false;
        } else if (strArgumento == "--camara" && iIndice + 1 < iTotalArgumentos) {
            stParametros.iIndiceCamara = std::stoi(pArgumentos[++iIndice]);
        } else if (strArgumento == "--factor" && iIndice + 1 < iTotalArgumentos) {
            const int iFactorLeido = std::stoi(pArgumentos[++iIndice]);
            stParametros.iFactorReduccion = std::clamp(iFactorLeido, iFACTOR_MINIMO, iFACTOR_MAXIMO);
        } else if (strArgumento == "--desenfocar") {
            stParametros.bUsarPixelado = false;
        } else if (strArgumento == "--imagen" && iIndice + 1 < iTotalArgumentos) {
            stParametros.bUsarImagenPrueba = true;
            stParametros.strRutaImagen = pArgumentos[++iIndice];
        } else if (strArgumento == "--sin-ventana") {
            stParametros.bModoSinVentana = true;
        } else {
            std::cerr << "[Error] Argumento no reconocido: " << strArgumento
                      << ". Usa --help para ver las opciones válidas." << std::endl;
            return false;
        }
    }
    return true;
}

/**
 * @brief Función principal del programa.
 */
int main(int iTotalArgumentos, char* pArgumentos[]) {
    // ------------------------------------------------------------------------
    // PASO 0: Leer parámetros opcionales de ejecución
    // ------------------------------------------------------------------------
    stParametrosPrograma stParametros;
    if (!bParsearArgumentos(iTotalArgumentos, pArgumentos, stParametros)) {
        return 0;
    }

    // ------------------------------------------------------------------------
    // PASO 1: Abrir la fuente de video (cámara web por defecto, o imagen de prueba)
    // ------------------------------------------------------------------------
    cv::VideoCapture capCamara;
    cv::Mat matImagenEstatica;

    if (stParametros.bUsarImagenPrueba) {
        // Modo opcional de prueba sobre una imagen fija
        matImagenEstatica = cv::imread(stParametros.strRutaImagen, cv::IMREAD_COLOR);
        if (matImagenEstatica.empty()) {
            std::cerr << "[Error] No se pudo abrir la imagen de prueba: "
                      << stParametros.strRutaImagen << std::endl;
            return 1;
        }
    } else {
        // Abrir la cámara web indicada (por defecto índice 0 -> /dev/video0)
        capCamara.open(stParametros.iIndiceCamara);
        if (!capCamara.isOpened()) {
            std::cerr << "[Error] No se pudo abrir la cámara web con índice "
                      << stParametros.iIndiceCamara << ".\n"
                      << "Verifica que la cámara esté conectada y no esté ocupada por otra aplicación."
                      << std::endl;
            return 1;
        }
    }

    // ------------------------------------------------------------------------
    // PASO 2: Definir resolución de trabajo (640 x 480) y ROI inicial
    // ------------------------------------------------------------------------
    // Resolución fija solicitada en la diapositiva del ejercicio: (640, 480)
    const cv::Size szResolucionTrabajo(iANCHO_TRABAJO, iALTO_TRABAJO);

    // ROI por defecto ubicado en la zona central (donde suele aparecer el rostro frente a la webcam):
    // esquina superior izquierda (x=200, y=110), ancho=240 px, alto=260 px.
    const cv::Rect rectRoiPorDefecto(200, 110, 240, 260);
    cv::Rect rectRegionInteres = rectRoiPorDefecto;

    // Variables de estado interactivo
    int iFactorReduccion  = stParametros.iFactorReduccion;
    bool bUsarPixelado    = stParametros.bUsarPixelado;
    int iContadorCapturas = 0;

    // Títulos de las 4 ventanas de visualización
    const std::string strTituloOriginal     = "1 - Fotograma Original (640x480)";
    const std::string strTituloCompletoAnon = "2 - Fotograma Completo Anonimizado";
    const std::string strTituloRoiAnon      = "3 - Solo ROI Anonimizado";
    const std::string strTituloFondoAnon    = "4 - Fondo Anonimizado (ROI Nitido)";

    vMostrarControlesConsola();
    vMostrarEstadoConsola(rectRegionInteres, iFactorReduccion, bUsarPixelado);

    if (!stParametros.bModoSinVentana) {
        vConfigurarVentanas(
            strTituloOriginal,
            strTituloCompletoAnon,
            strTituloRoiAnon,
            strTituloFondoAnon
        );
    }

    // ------------------------------------------------------------------------
    // PASO 3: Bucle principal de captura y procesamiento en tiempo real
    // ------------------------------------------------------------------------
    bool bEjecutando = true;
    while (bEjecutando) {
        cv::Mat matFotogramaCrudo;

        if (stParametros.bUsarImagenPrueba) {
            matFotogramaCrudo = matImagenEstatica.clone();
        } else {
            // Leer un nuevo fotograma desde la cámara web
            const bool bCapturaExitosa = capCamara.read(matFotogramaCrudo);
            if (!bCapturaExitosa || matFotogramaCrudo.empty()) {
                std::cerr << "[Error] No se pudo leer el fotograma desde la cámara web." << std::endl;
                break;
            }
        }

        // --------------------------------------------------------------------
        // PASO 4: Redimensionar el fotograma capturado a (640, 480) píxeles
        // --------------------------------------------------------------------
        cv::Mat matFotogramaOriginal;
        cv::resize(
            matFotogramaCrudo,
            matFotogramaOriginal,
            szResolucionTrabajo,
            0.0,
            0.0,
            cv::INTER_AREA
        );

        // Validar que el ROI esté siempre dentro de los límites de (640, 480)
        rectRegionInteres = rectValidarRoi(
            rectRegionInteres,
            matFotogramaOriginal.cols,
            matFotogramaOriginal.rows,
            rectRoiPorDefecto
        );

        // Seleccionar el método de interpolación al ampliar en cv::resize():
        //   - cv::INTER_NEAREST -> efecto pixelado (bloques cuadrados)
        //   - cv::INTER_LINEAR  -> efecto desenfocado (pérdida suave de nitidez)
        const int iMetodoAmpliacion = bUsarPixelado ? cv::INTER_NEAREST : cv::INTER_LINEAR;

        // --------------------------------------------------------------------
        // PASO 5A: Anonimizar el fotograma COMPLETO usando únicamente cv::resize()
        // --------------------------------------------------------------------
        const cv::Mat matFotogramaCompletoAnon = matAnonimizarConResize(
            matFotogramaOriginal,
            iFactorReduccion,
            iMetodoAmpliacion
        );

        // --------------------------------------------------------------------
        // PASO 5B: Anonimizar ÚNICAMENTE el área del ROI (fondo nítido)
        // --------------------------------------------------------------------
        // Se clona el fotograma original para no alterar la imagen base (en OpenCV
        // un ROI es una vista que comparte memoria con su matriz padre).
        cv::Mat matRoiAnonimizado = matFotogramaOriginal.clone();

        // Extraer la vista (submatriz) correspondiente al ROI definido
        cv::Mat matVistaRoiDestino = matRoiAnonimizado(rectRegionInteres);

        // Aplicar reducción + ampliación con cv::resize() exclusivamente sobre el ROI
        const cv::Mat matSubimagenRoiAnon = matAnonimizarConResize(
            matVistaRoiDestino,
            iFactorReduccion,
            iMetodoAmpliacion
        );

        // Sobrescribir la vista del ROI con la versión anonimizada
        matSubimagenRoiAnon.copyTo(matVistaRoiDestino);

        // --------------------------------------------------------------------
        // PASO 5C: Anonimizar el FONDO sin afectar el ROI (efecto privacidad Zoom)
        // --------------------------------------------------------------------
        // Partimos de una copia del fotograma completamente anonimizado
        cv::Mat matFondoAnonimizado = matFotogramaCompletoAnon.clone();

        // Extraemos el ROI nítido del fotograma original y lo copiamos sobre el
        // mismo rectángulo ROI del fotograma anonimizado: solo el fondo queda borroso/pixelado
        const cv::Mat matVistaRoiOriginalNitido = matFotogramaOriginal(rectRegionInteres);
        cv::Mat matVistaRoiSobreFondoAnon       = matFondoAnonimizado(rectRegionInteres);
        matVistaRoiOriginalNitido.copyTo(matVistaRoiSobreFondoAnon);

        // --------------------------------------------------------------------
        // PASO 6: Mostrar resultados en pantalla o guardar y salir si --sin-ventana
        // --------------------------------------------------------------------
        if (stParametros.bModoSinVentana) {
            ++iContadorCapturas;
            const std::string strPrefijoModo = bUsarPixelado ? "pixelado" : "desenfocado";
            vGuardarCapturas(
                stParametros.strCarpetaSalida,
                iContadorCapturas,
                strPrefijoModo,
                matFotogramaOriginal,
                matFotogramaCompletoAnon,
                matRoiAnonimizado,
                matFondoAnonimizado
            );
            break;
        }

        // Exhibir las 4 vistas en tiempo real
        cv::imshow(strTituloOriginal, matFotogramaOriginal);
        cv::imshow(strTituloCompletoAnon, matFotogramaCompletoAnon);
        cv::imshow(strTituloRoiAnon, matRoiAnonimizado);
        cv::imshow(strTituloFondoAnon, matFondoAnonimizado);

        // --------------------------------------------------------------------
        // PASO 7: Atender interacciones de teclado en tiempo real
        // --------------------------------------------------------------------
        // waitKey(30) espera ~30 ms (~33 FPS) permitiendo refrescar las ventanas
        const int iTeclaPresionada = cv::waitKey(30) & 0xFF;

        if (iTeclaPresionada == iTECLA_ESCAPE || iTeclaPresionada == 'q' || iTeclaPresionada == 'Q') {
            // Salir del bucle principal
            bEjecutando = false;
        } else if (iTeclaPresionada == 'm' || iTeclaPresionada == 'M') {
            // Alternar entre pixelado (INTER_NEAREST) y desenfocado (INTER_LINEAR)
            bUsarPixelado = !bUsarPixelado;
            vMostrarEstadoConsola(rectRegionInteres, iFactorReduccion, bUsarPixelado);
        } else if (iTeclaPresionada == '+' || iTeclaPresionada == '=') {
            // Aumentar intensidad de anonimización (bloques más grandes / menos nitidez)
            iFactorReduccion = std::min(iFACTOR_MAXIMO, iFactorReduccion + iPASO_FACTOR);
            vMostrarEstadoConsola(rectRegionInteres, iFactorReduccion, bUsarPixelado);
        } else if (iTeclaPresionada == '-' || iTeclaPresionada == '_') {
            // Disminuir intensidad de anonimización (bloques más finos / más detalle)
            iFactorReduccion = std::max(iFACTOR_MINIMO, iFactorReduccion - iPASO_FACTOR);
            vMostrarEstadoConsola(rectRegionInteres, iFactorReduccion, bUsarPixelado);
        } else if (iTeclaPresionada == 'r' || iTeclaPresionada == 'R') {
            // Permitir al alumno definir un nuevo ROI arrastrando con el ratón (visto en clase)
            std::cout << "  -> Selecciona el nuevo ROI con el ratón y presiona ENTER o ESPACIO "
                      << "(o 'c' para cancelar)..." << std::endl;
            const std::string strTituloSelector = "Seleccionar ROI (arrastra y presiona ENTER)";
            const cv::Rect rectNuevoRoi = cv::selectROI(
                strTituloSelector,
                matFotogramaOriginal,
                true,   // Mostrar cruz guía
                false   // Dibujar desde la esquina superior izquierda
            );
            cv::destroyWindow(strTituloSelector);

            // Validar que el usuario no canceló la selección
            if (rectNuevoRoi.width >= iTAMANO_MINIMO_ROI && rectNuevoRoi.height >= iTAMANO_MINIMO_ROI) {
                rectRegionInteres = rectValidarRoi(
                    rectNuevoRoi,
                    matFotogramaOriginal.cols,
                    matFotogramaOriginal.rows,
                    rectRegionInteres
                );
                std::cout << "  -> Nuevo ROI aplicado correctamente." << std::endl;
            } else {
                std::cout << "  -> Selección cancelada; se mantiene el ROI anterior." << std::endl;
            }
            vMostrarEstadoConsola(rectRegionInteres, iFactorReduccion, bUsarPixelado);
        } else if (iTeclaPresionada == 'o' || iTeclaPresionada == 'O') {
            // Restaurar el ROI centrado por defecto
            rectRegionInteres = rectRoiPorDefecto;
            std::cout << "  -> ROI restaurado al área central por defecto." << std::endl;
            vMostrarEstadoConsola(rectRegionInteres, iFactorReduccion, bUsarPixelado);
        } else if (iTeclaPresionada == 'g' || iTeclaPresionada == 'G') {
            // Guardar capturas de las 4 vistas en la carpeta resultados/
            ++iContadorCapturas;
            const std::string strPrefijoModo = bUsarPixelado ? "pixelado" : "desenfocado";
            vGuardarCapturas(
                stParametros.strCarpetaSalida,
                iContadorCapturas,
                strPrefijoModo,
                matFotogramaOriginal,
                matFotogramaCompletoAnon,
                matRoiAnonimizado,
                matFondoAnonimizado
            );
        }
    }

    // ------------------------------------------------------------------------
    // PASO 8: Liberar recursos de cámara y cerrar todas las ventanas de OpenCV
    // ------------------------------------------------------------------------
    if (capCamara.isOpened()) {
        capCamara.release();
    }
    if (!stParametros.bModoSinVentana) {
        cv::destroyAllWindows();
    }

    std::cout << "Programa finalizado correctamente." << std::endl;
    return 0;
}
