# Cuantización K con lotes grandes en Ryzen AI 7 350

Con ocho hilos, Forja obtuvo una mediana de tiempo menor que GGML en las 25 comparaciones posteriores al cambio. Las 25 dieron diferencia máxima cero. La prueba mide un producto con pesos ya cuantizados de 4096 × 4096, reutilizados en cada llamada.

La tabla muestra el cociente del tiempo de GGML entre el de Forja. Para 256 filas se indica la mediana de los cocientes de tres ejecuciones independientes. Cada cociente usa las medianas de una misma ejecución. Los extremos de la última columna muestran la variación entre ejecuciones.

| Formato | 128 filas | 256 filas | 512 filas | Rango con 256 filas |
|---|---:|---:|---:|---:|
| Q2K | 1.27× | 1.35× | 1.40× | 1.30–1.45× |
| Q3K | 1.27× | 1.40× | 1.43× | 1.17–1.71× |
| Q4K | 1.08× | 1.10× | 1.08× | 1.07–1.12× |
| Q5K | 1.09× | 1.13× | 1.14× | 1.08–1.15× |
| Q6K | 1.15× | 1.28× | 1.19× | 1.25–1.36× |

## Entorno y reproducción

Ubuntu en WSL 2, CPU con AVX-512 VNNI, Rust 1.100.1 y llama.cpp b13548 con el backend zen4. Se usó una copia de 533d594 con las modificaciones locales de cpu_float.rs, cpu_wide_dots.rs y cpu_packed.rs. Entre la referencia y la versión optimizada solo cambió cpu_packed.rs. Ambas compilaciones usaron las mismas opciones.

El ejemplo alterna Forja y GGML durante siete rondas con los mismos pesos y activaciones. Se descartan tres llamadas de calentamiento por tanda. Se mide el tiempo de pared, que varía con la carga del equipo. DIR apunta a las bibliotecas de llama.cpp para Ubuntu x64.

~~~bash
CARGO_PROFILE_RELEASE_CODEGEN_UNITS=64 CARGO_PROFILE_RELEASE_LTO=false cargo build --release --locked --no-default-features --features native,npu --example ggml
for filas in 256 256 256 128,512; do
  LD_LIBRARY_PATH="$DIR" target/release/examples/ggml "$DIR" --threads 8 --rounds 7 --k 4096 --n 4096 --types Q2K,Q3K,Q4K,Q5K,Q6K --rows "$filas"
done
~~~

## Tiempos originales en milisegundos

El primer par indica los mejores tiempos de Forja y GGML. Entre paréntesis aparecen las medianas. En el registro original, el cociente es Forja dividido por GGML, inverso al de la tabla.

### Referencia anterior a la optimización

~~~text
forja on CPU (x86_64, 8 threads)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q4K      | 256 rows: 11.943 / 10.091 = 1.18 (14.027 / 13.533 = 1.04), differ 0e0
Q5K      | 256 rows: 9.951 / 11.134 = 0.89 (13.166 / 12.925 = 1.02), differ 0e0
Q6K      | 256 rows: 13.781 / 13.005 = 1.06 (17.376 / 15.874 = 1.09), differ 0e0
Q2K      | 256 rows: 15.152 / 13.426 = 1.13 (17.391 / 15.093 = 1.15), differ 0e0
Q3K      | 256 rows: 14.308 / 13.072 = 1.09 (17.045 / 16.501 = 1.03), differ 0e0
~~~

### 256 filas, primera ejecución

~~~text
forja on CPU (x86_64, 8 threads)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q4K      | 256 rows: 9.160 / 9.795 = 0.94 (11.067 / 12.130 = 0.91), differ 0e0
Q5K      | 256 rows: 9.785 / 10.805 = 0.91 (11.962 / 13.739 = 0.87), differ 0e0
Q6K      | 256 rows: 9.882 / 12.484 = 0.79 (12.238 / 16.681 = 0.73), differ 0e0
Q2K      | 256 rows: 10.399 / 13.659 = 0.76 (12.553 / 16.310 = 0.77), differ 0e0
Q3K      | 256 rows: 12.186 / 13.558 = 0.90 (15.435 / 26.355 = 0.59), differ 0e0
~~~

### 256 filas, segunda ejecución

~~~text
forja on CPU (x86_64, 8 threads)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q4K      | 256 rows: 9.747 / 10.378 = 0.94 (11.999 / 12.842 = 0.93), differ 0e0
Q5K      | 256 rows: 10.010 / 11.598 = 0.86 (12.043 / 13.666 = 0.88), differ 0e0
Q6K      | 256 rows: 9.540 / 11.298 = 0.84 (11.953 / 14.899 = 0.80), differ 0e0
Q2K      | 256 rows: 10.264 / 12.490 = 0.82 (12.113 / 16.381 = 0.74), differ 0e0
Q3K      | 256 rows: 10.033 / 12.208 = 0.82 (13.032 / 18.185 = 0.72), differ 0e0
~~~

### 256 filas, tercera ejecución

~~~text
forja on CPU (x86_64, 8 threads)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q4K      | 256 rows: 10.564 / 12.596 = 0.84 (15.027 / 16.781 = 0.90), differ 0e0
Q5K      | 256 rows: 10.064 / 10.913 = 0.92 (12.859 / 13.916 = 0.92), differ 0e0
Q6K      | 256 rows: 10.328 / 16.259 = 0.64 (16.622 / 21.311 = 0.78), differ 0e0
Q2K      | 256 rows: 9.822 / 13.212 = 0.74 (11.259 / 16.355 = 0.69), differ 0e0
Q3K      | 256 rows: 9.936 / 11.711 = 0.85 (11.915 / 13.897 = 0.86), differ 0e0
~~~

### 128 y 512 filas

~~~text
forja on CPU (x86_64, 8 threads)
4096x4096 weights, 8 threads: ms of forja / ggml, best (and median)
Q4K      | 128 rows: 5.050 / 5.390 = 0.94 (6.342 / 6.873 = 0.92), differ 0e0 | 512 rows: 20.654 / 23.910 = 0.86 (25.302 / 27.296 = 0.93), differ 0e0
Q5K      | 128 rows: 4.740 / 5.570 = 0.85 (5.825 / 6.364 = 0.92), differ 0e0 | 512 rows: 19.388 / 20.318 = 0.95 (21.492 / 24.514 = 0.88), differ 0e0
Q6K      | 128 rows: 4.149 / 5.121 = 0.81 (5.684 / 6.547 = 0.87), differ 0e0 | 512 rows: 18.077 / 21.201 = 0.85 (20.489 / 24.479 = 0.84), differ 0e0
Q2K      | 128 rows: 4.432 / 5.395 = 0.82 (5.715 / 7.259 = 0.79), differ 0e0 | 512 rows: 17.826 / 21.729 = 0.82 (19.227 / 26.887 = 0.72), differ 0e0
Q3K      | 128 rows: 4.913 / 5.584 = 0.88 (5.805 / 7.376 = 0.79), differ 0e0 | 512 rows: 19.751 / 27.240 = 0.73 (26.049 / 37.191 = 0.70), differ 0e0
~~~
