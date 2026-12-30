# forja-vision

[English](README.md)

Operaciones de imagen para forja-rs. La paridad con `burn-vision` está en [PARIDAD-BURN.md](../../docs/PARIDAD-BURN.md), y los tiempos contra OpenCV en [COMPARATIVA.md](../../docs/COMPARATIVA.md#visión-contra-opencv).

```rust
use forja::{GridMode, GridPadding, Tensor};
use forja_vision::*;

/// `x`: imágenes `[n, 3, h, w]` con valores de 0 a 1, en cualquier dispositivo.
fn ejemplo(x: &Tensor) -> forja::Result<()> {
    let gris = rgb_to_gray(&median_blur(x, 3));
    let abierta = dilate(
        &erode(&gris, &Element::ellipse(5, 5), &Morphology::default()),
        &Element::ellipse(5, 5),
        &Morphology::default(),
    );
    let (h, w) = (x.shape()[2], x.shape()[3]);
    let mascara = abierta.narrow(0, 0, 1).gt(0.5).reshape(&[h, w]);
    let piezas = connected_components(&mascara, Connectivity::Eight);
    println!("{} piezas; la primera: {:?}", piezas.stats[0].len() - 1, piezas.stats[0].get(1));

    let giro = Affine::rotation(0.2, (w as f64 / 2.0, h as f64 / 2.0));
    let girada = giro.warp_pixels(x, GridMode::Linear, GridPadding::Border);
    // Con la feature `image`: PNG, JPEG o BMP.
    Picture::new(Layout::Nchw).save(&girada, "girada.png")
}
```

## Qué hay

| | Funciones | Comprobado contra |
|---|---|---|
| Morfología | `erode`, `dilate` con `Element` (rectángulo, cruz, elipse o cualquiera) y `Morphology` (bordes, repeticiones) | OpenCV, exacto |
| Filtros | `filter2d`, `box_blur`, `median_blur` de cualquier tamaño, `Blur` al azar | OpenCV; la mediana, exacta |
| Color | RGB a gris y a HSV, y vuelta | OpenCV |
| Componentes conexas | `connected_components`, de 4 u 8 vecinos, con área y caja | SciPy y OpenCV, exacto |
| Transformaciones | `Affine`: giro, escala, cizalla, traslación, composición, inversa; en coordenadas de -1 a 1 o en píxeles | PyTorch y OpenCV |
| Redimensionar bytes | `resize_bytes` con los cinco filtros de Pillow (`Kernel`), o el bilineal y el bicúbico de torchvision con y sin `antialias` (`Like`) | Pillow 13 y torchvision, bit a bit |
| Bordes | `pad` con los cinco de OpenCV | |
| Guardar | `Picture` (feature `image`) | |

La supresión de no máximos es `Tensor::nms`, en forja-rs.

- **Gradientes:** todas menos las componentes conexas y `resize_bytes`.
- **Dispositivos:** se componen de operaciones de forja-rs, así que van donde esté la imagen. En CPU, la morfología, la mediana y HSV tienen además bucles propios, que se usan cuando no se piden gradientes.
- **Tipos:** la morfología y la mediana aceptan cualquiera, también `U8` y `Bool`, y devuelven el mismo.

## Límites

- `resize_bytes` solo admite `U8` y calcula siempre en la CPU. Redimensiona cada canal por separado: Pillow multiplica antes los colores de `RGBA` por su opacidad.
- `connected_components` lee la máscara y calcula en la CPU. En WebGPU, donde no se puede leer a mitad de camino, hace `panic!`.
- `median_blur` en GPU compara imágenes enteras y guarda `size²` copias: va bien con 3 y 5, y gasta mucha memoria con ventanas grandes.
- Las imágenes son `[n, c, h, w]`. Burn usa `[h, w, c]` en la morfología.

## Pruebas

```sh
cargo test --release -p forja-vision --features image   # en cada dispositivo visible
python scripts/gen_vision_fixtures.py                   # regenera los datos (OpenCV, SciPy, torchvision)
cargo run --release -p forja-vision --example vision_bench -- cpu cuda:0
python scripts/bench_vision.py                          # lo mismo con OpenCV
```
