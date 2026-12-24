# forja-remote

Usa la GPU de otra máquina como un dispositivo más de forja-rs. Es opcional: el núcleo no depende de este crate. Equivale a `burn-remote` y a la parte pública de `burn-router`.

## Usarlo

En la máquina que presta la GPU:

```sh
openssl rand -hex 32 > token
cargo run --release -p forja-remote --bin forja-serve -- --devices cuda:0,cpu --listen 0.0.0.0:7717 --token-file token
```

En el programa:

```rust
forja_remote::enable();                              // una vez; el token va en FORJA_REMOTE_TOKEN
let gpu = Device::open("remote:gpu-box:0")?;         // o remote:HOST:PUERTO:N
```

Lo demás no cambia: tensores, gradientes, optimizadores y `Setup --device` funcionan igual. Se pueden mezclar dispositivos de varias máquinas con los locales, también en `DataParallel` y `Device::sharded`.

| Pieza | Qué es |
|---|---|
| `forja-serve` | El servidor como programa. `--help` da las opciones |
| `Server`, `Serving` | Lo mismo desde código: token por cliente (`authorize`), límites, registro (`watch`) |
| `Host`, `Options` | Una conexión y sus dispositivos, sin pasar por el identificador de texto |
| `Token` | El secreto compartido, de 16 caracteres o más |
| `Traffic`, `Event`, `Host::round_trip` | Bytes, peticiones y esperas; quién entra y sale; lo que tarda un viaje |

## Seguridad

- **Sin cifrar.** Quien esté en medio puede leer y cambiar los tensores. Fuera de una red de confianza, usa un túnel: `ssh -L 7717:localhost:7717 gpu-box` y después `remote:localhost:0`. También vale una VPN.
- **Escucha solo en la propia máquina** si no se pide otra cosa. Abrirlo a la red sin token es un error.
- **El token no viaja:** cada lado demuestra que lo conoce (HMAC-SHA256 con números de un solo uso). El cliente también rechaza un servidor que no lo conozca. Quien grabe una conexión puede probar tokens por su cuenta: usa uno largo y al azar.
- **Todo lo que llega se comprueba** antes de tocar el dispositivo: tamaños, geometría, índices y memoria. Los kernels de CUDA, HIP y OpenCL no vigilan sus límites.
- **Cada cliente ve solo sus tensores** y tiene un tope de memoria: el 80 % de la del dispositivo si no se indica otro (`--memory`).
- **Kernels propios:** solo los que el servidor registre con `Server::kernel`. `--trust-kernels` acepta los del cliente, que es dejarle ejecutar código en la máquina.
- **No hay límite de tiempo:** un cliente puede tener ocupado el dispositivo.

## Desde el navegador

`Host::connect("ws://localhost:7717", &opciones).await`, con el mismo servidor. La página tiene que estar permitida: `--origin https://ejemplo.org`. Una página servida por HTTPS necesita `wss://`, es decir, un proxy con TLS delante.

## Lo que cuesta la distancia

Las operaciones se envían sin esperar respuesta. **Solo leer un valor cuesta un viaje**, así que entrenar apenas nota la distancia si no se lee la pérdida en cada paso.

Medido con `examples/remote_bench` entre dos procesos de la misma máquina, a carga 26-36. La distancia se simula retrasando los bytes. **Son orientativos: no se ha probado entre dos máquinas ni con una red de verdad.**

| RTX 5060 Ti (CUDA) | Local | Otro proceso | A 1 ms | A 10 ms |
|---|---:|---:|---:|---:|
| Un viaje, mediana (ms) | | 0,019 | 1,55 | 11,1 |
| Operación y lectura, la mejor (ms) | 0,33 | 0,11 | 1,77 | 10,6 |
| Operación sin leer, en cadena (us) | 4,7 | 7,0 | 8,9 | 14,5 |
| Subir (MiB/s) | 1997 | 403 | 388 | 128 |
| Bajar (MiB/s) | 3168 | 571 | 602 | 185 |
| Época de MNIST, 3 rondas (s) | 2,63-2,85 | 2,58-3,08 | 2,11-3,15 | 2,13-3,34 |

- **Los pesos salen idénticos, bit a bit,** a los del mismo dispositivo en local: una época entera en CUDA y en CPU, en las tres rondas.
- **Una época son 152 000 peticiones y 193 MB subidos,** casi todo imágenes.
- **Las diferencias de MNIST entre columnas son ruido:** otros programas usaban la GPU. Dentro de él no se ve el coste de la distancia.
- **Mover tensores grandes sí se nota:** 5 veces más lento que en local, sin contar la red.

Para repetirlo:

```sh
cargo build --release -p forja-remote --bins --example remote_bench
target/release/examples/remote_bench cuda:0 --delay 0,1,10 --data data/mnist
```

## Diferencias con un dispositivo local

- **Los errores llegan después:** una operación que no cabe en memoria falla al leer algo que dependa de ella, o en el siguiente `Device::sync`. Termina con `sync` lo que vaya dentro de `attempt`.
- **Si se corta la conexión, los tensores se pierden** y las operaciones dan error. `Device::open` vuelve a conectar. Guarda checkpoints.
- **Los tipos de 64 bits calculan en 32,** como en una GPU, aunque el dispositivo sea una CPU.
- **La primera vez que se usa una operación rápida** se pregunta si el dispositivo la tiene: un viaje por operación y tamaño. En el navegador, que no puede esperar, esa primera vez se calcula por el camino general.
- Cliente y servidor tienen que ser de la misma versión.

## Qué está probado

| | Estado |
|---|---|
| 174 tests de forja-rs (PyTorch, gradientes, capas, optimizadores, tipos) a través de la conexión | ✅ CPU, CUDA, HIP, OpenCL y Vulkan (RTX y Radeon) |
| Entrenar en otro proceso con los mismos bits | ✅ los mismos |
| Clientes que mandan basura, mienten en los tamaños o cambian bytes al azar | ✅ los mismos |
| Navegador: 339 comprobaciones contra un servidor | ✅ Chrome 159 y Firefox 162, con CPU y CUDA |
| Navegador: una época de MNIST | ✅ Chrome 159 y Firefox 162, con CPU y CUDA |
| Dos máquinas y una red de verdad | ❌ sin probar |
| Servidor en Windows y macOS | ❌ sin probar |
| NPU | ❌ sin probar |

## Por qué TCP y WebSocket, y no Iroh

Burn usa Iroh por defecto: conecta máquinas detrás de un router y cifra. Depende de una biblioteca muy grande, y un túnel SSH o una VPN dan lo mismo. Aquí el transporte es TCP, y WebSocket para navegadores, sobre el mismo puerto.

## Lo que falta

- **Copiar entre dos servidores sin pasar por el programa.** Entre dispositivos del mismo servidor ya es directo.
- **Cierre ordenado:** parar el servidor corta a los clientes.
- **Tráfico por tipo de operación:** solo hay totales.

Los tres están en la tarjeta `t_9de9f3c6`.
