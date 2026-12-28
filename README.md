# Clasificación de tráfico de red con CICDarknet2020

El prototipo aprende a predecir la columna Label de cada flujo a partir de sus características. El script que ejecuta este experimento es prototype.pyw. main.py contiene otro ejercicio con MNIST.

## Reproducir el experimento

1. Descarga CICDarknet2020 desde la [Universidad de New Brunswick](https://www.unb.ca/cic/datasets/darknet2020.html). Descomprime el archivo y coloca DarknetFinal.csv junto a prototype.pyw. Comprueba que contenga la columna Label.
2. Desde la raíz y con un entorno virtual activo, ejecuta python -m pip install pandas numpy scikit-learn.
3. Ejecuta python prototype.pyw desde la terminal para ver la exactitud en consola.

## Cómo interpretar el resultado

El script excluye identificadores de flujo, direcciones IP, marcas de tiempo y la segunda etiqueta. Imputa valores numéricos, codifica categorías y entrena 100 árboles. Reserva el 20 % de las filas para evaluación con semilla 42. La exactitud expresa la fracción de etiquetas correctas en esa partición. Para medir el desempeño en clases minoritarias hace falta evaluar cada clase por separado.


### Créditos y Agradecimientos

Este proyecto utiliza el conjunto de datos CICDarknet2020 para crear una ia unificada para detectar anomalias en un trafico de red. Agradecemos a los autores del conjunto de datos y al siguiente artículo por hacer disponible este recurso para la comunidad de investigación:

> Arash Habibi Lashkari, Gurdip Kaur, y Abir Rahali, "DIDarknet: A Contemporary Approach to Detect and Characterize the Darknet Traffic using Deep Image Learning", presentado en la 10th International Conference on Communication and Network Security, Tokio, Japón, noviembre de 2020.

El conjunto de datos CICDarknet2020 está licenciado, se permite su redistribución, republicación y espejo en cualquier forma, permitiendo su uso y redistribución bajo la condición de incluir la cita apropiada al conjunto de datos y al artículo mencionado.
