cmake_minimum_required(VERSION 3.16)
project(anonimizacion_roi LANGUAGES CXX)

# Estándar C++17 (necesario para std::filesystem y std::clamp)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Buscar la biblioteca OpenCV instalada en el sistema
find_package(OpenCV REQUIRED)

# Definir el ejecutable principal
add_executable(anonimizacion_roi src/main.cpp)

# Activar advertencias útiles del compilador
target_compile_options(anonimizacion_roi PRIVATE -Wall -Wextra -O2)

# Incluir encabezados y enlazar bibliotecas de OpenCV
target_include_directories(anonimizacion_roi PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(anonimizacion_roi PRIVATE ${OpenCV_LIBS})
