# Apuntes digitales del EDI: escaneos a texto

Programa que pasa los textos escaneados de los [apuntes digitales del EDI](https://edipsicouba.net.ar/apuntes-digitales/) a texto limpio, como si estuvieran escritos en Word: se puede leer, seleccionar y copiar, y pesa mucho menos.

En este repositorio está **solo el programa**. Los textos no pasan por acá: cada máquina de GitHub los baja del Drive del EDI, los procesa y le devuelve el resultado al buzón del EDI (una implementación aparte del script de la planilla de apuntes).

## Qué hace con cada PDF

1. Si ya es digital (hecho en Word, Docs, libro digital), lo deja como está.
2. Si es un escaneo: gira las páginas que están de costado, separa las hojas con dos páginas, endereza, lee el texto (OCR en castellano) y arma un documento nuevo con párrafos, títulos, figuras recortadas y notas. Los números entre corchetes marcan dónde empieza cada página del original, para citar.
3. Si la lectura sale floja (máquina de escribir, fotocopia gastada), lo marca como «Difícil» y no lo toca.
4. Si salió bien, el PDF del EDI pasa a ser la versión en texto (mismo enlace) y la versión escaneada queda guardada en el historial de ese mismo archivo. El Word queda en la carpeta «Versiones en Word».

Todo queda anotado en la hoja «Versión en texto» de la planilla de apuntes.

## Cuándo corre

- Todos los días a las 6 (Buenos Aires), con 4 máquinas: convierte lo que se haya sumado.
- A mano, desde **Actions › Pasar escaneos a texto › Run workflow**: con «Tanda grande» usa 20 máquinas a la vez (para la primera pasada). Cada máquina trabaja hasta 5 horas y media; lo que quede sigue en la próxima.

## Secretos (Settings › Secrets and variables › Actions)

- `EDI_URL`: dirección del buzón (la implementación «Buzón versión en texto» del script).
- `EDI_CLAVE`: la clave que muestra la planilla en «Apuntes digitales › Clave para GitHub».

## Probar en una computadora

```
sudo apt install tesseract-ocr tesseract-ocr-spa libreoffice-writer
pip install -r requirements.txt
python -c "from conversor import texto; print(texto.convertir('escaneo.pdf', 'salida.docx', 'Título'))"
```
