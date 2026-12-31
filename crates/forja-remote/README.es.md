# forja-remote

[English](README.md)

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
| `Host::operations` | Lo mismo por operación: `MatMul`, `Upload`, `Read`... |
| `Server::peer`, `--peer` | Los servidores a los que este puede ir a buscar tensores |
| `Serving::drain` | Deja de aceptar clientes y espera, con un tope, a que los que hay se vayan |
| `Cluster`, `discover`, `group` | [Varias máquinas](#varias-máquinas) |

## De un servidor a otro

`x.to_device(&otro)` entre dos servidores pasa por el programa. Si el de destino tiene al otro en su lista, va a buscar el tensor él mismo:

```sh
forja-serve --listen 0.0.0.0:7717 --token-file token --peer gpu-b:7717   # en gpu-a
forja-serve --listen 0.0.0.0:7717 --token-file token --peer gpu-a:7717   # en gpu-b
```

- **Hace falta en los dos** para que los gradientes también vuelvan por el camino corto.
- **La dirección es la misma para todos:** la que usa el programa (`remote:gpu-a:0` es `gpu-a:7717`) tiene que servirle también al otro servidor. Con un túnel a `localhost` no coincide, y el tensor pasa por el programa, como sin lista.
- **Cada copia cuesta un viaje al servidor de origen,** que da un permiso al azar: vale para un tensor, una vez y 120 segundos. Mientras el otro no lo recoge, ocupa sitio del cliente aunque lo haya liberado.
- Desde el navegador no se usa: no puede esperar el permiso.

## Varias máquinas

```rust
let opciones = Options::new().token(token);
let cluster = Cluster::connect(&["gpu-a", "gpu-b:7718"], &opciones)?;
println!("{cluster}");                               // dispositivos y memoria libre
let enlaces = cluster.links()?;                      // para `forja::flow`, que elige el reparto
let grupo = forja_remote::group(rango, 2, "gpu-a:29500", &token)?; // en cada proceso, para entrenar juntos
```

- **Encontrar servidores:** los que arrancan con `--announce` (`Server::announce`) responden a `discover` en la red local, por IPv4. Solo dicen su dirección, y cualquiera puede responder: el token decide después si es el bueno.
- **Procesos:** `group` da un `process::Group` cuyos procesos demuestran que conocen el token, y `Group::links` mide la red entre ellos. Tú arrancas el programa en cada máquina: aquí nada lanza programas en otra.
- **Verlo:** `cargo run --release -p forja-remote --example cluster -- gpu-a gpu-b:7718`. Sin direcciones, usa los servidores que encuentre.

## Seguridad

- **Sin cifrar.** Quien esté en medio puede leer y cambiar los tensores. Fuera de una red de confianza, usa un túnel: `ssh -L 7717:localhost:7717 gpu-box` y después `remote:localhost:0`. También vale una VPN.
- **Escucha solo en la propia máquina** si no se pide otra cosa. Abrirlo a la red sin token es un error.
- **El token no viaja:** cada lado demuestra que lo conoce (HMAC-SHA256 con números de un solo uso). El cliente también rechaza un servidor que no lo conozca. Quien grabe una conexión puede probar tokens por su cuenta: usa uno largo y al azar.
- **Todo lo que llega se comprueba** antes de tocar el dispositivo: tamaños, geometría, índices y memoria. Los kernels de CUDA, HIP y OpenCL no vigilan sus límites.
- **Cada cliente ve solo sus tensores** y tiene un tope de memoria: el 80 % de la del dispositivo si no se indica otro (`--memory`).
- **Un servidor no se conecta a ningún otro** que no esté en su lista, vacía por defecto. No enseña el token: solo el permiso de un tensor.
- **Kernels propios:** solo los que el servidor registre con `Server::kernel`. `--trust-kernels` acepta los del cliente, que es dejarle ejecutar código en la máquina.
- **No hay límite de tiempo:** un cliente puede tener ocupado el dispositivo.

## Desde el navegador

`Host::connect("ws://localhost:7717", &opciones).await`, con el mismo servidor. La página tiene que estar permitida: `--origin https://ejemplo.org`. Una página servida por HTTPS necesita `wss://`, es decir, un proxy con TLS delante.

## Lo que cuesta la distancia

Las operaciones se envían sin esperar respuesta. **Solo leer un valor cuesta un viaje**, así que al entrenar la distancia pesa poco si no se lee la pérdida en cada paso.

Medido con `examples/remote_bench` entre dos procesos de la misma máquina, a carga 33-44 y con la GPU compartida. La distancia se simula retrasando los bytes. **Son orientativos: no se ha probado entre dos máquinas ni con una red de verdad.**

| RTX 5060 Ti (CUDA) | Local | Otro proceso | A 10 ms |
|---|---:|---:|---:|
| Un viaje, mediana (ms) | | 0,024 | 10,7 |
| Operación y lectura, mediana (ms) | 0,015 | 0,108 | 12,7 |
| Operación sin leer, en cadena (us) | 7,0 | 11,4 | 14,4 |
| Subir (MiB/s) | 1091 | 181 | 239 |
| Bajar (MiB/s) | 1685 | 417 | 374 |
| Época de MNIST, 3 rondas (s) | 0,68-1,21 | 1,01-1,24 | 1,12-1,27 |

- **Los pesos salen idénticos, bit a bit,** a los del mismo dispositivo en local: una época entera en CUDA y en CPU, en las tres rondas.
- **Entrenar en remoto cuesta algo:** la mejor época remota tarda 1,5 veces lo que la mejor local. MNIST es un mal caso, porque son operaciones muy cortas; con la GPU muy ocupada la diferencia no se ve.
- **De 0 a 10 ms de distancia casi no cambia:** 152 000 peticiones y solo 14 esperas por época.
- **Mover tensores grandes se nota:** de 4 a 6 veces más lento que en local, sin contar la red.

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
| Copia directa entre servidores, con gradientes, permisos y cierre ordenado | ✅ CPU, en una máquina. En GPU, sin probar |
| Varios servidores a la vez, `group` con intrusos y `discover` | ✅ CPU, en una máquina. En una red de verdad, sin probar |
| Dos máquinas y una red de verdad | ❌ sin probar |
| Servidor en Windows y macOS | ❌ sin probar |
| NPU | ❌ sin probar |

## Por qué TCP y WebSocket, y no Iroh

Burn usa Iroh por defecto: conecta máquinas detrás de un router y cifra. Depende de una biblioteca muy grande, y un túnel SSH o una VPN dan lo mismo. Aquí el transporte es TCP, y WebSocket para navegadores, sobre el mismo puerto.

## Lo que falta

- **Cifrar.** Hace falta un túnel, una VPN o un proxy con TLS.
- **`forja-serve` no cierra en orden:** `Serving::drain` es de la biblioteca, y el programa corta a los clientes al pararlo.
