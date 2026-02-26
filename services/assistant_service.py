from dotenv import load_dotenv
load_dotenv() 
from openai import OpenAI
from openai.types.responses import ResponseTextDeltaEvent
from openai.types.shared.reasoning import Reasoning
from pydantic import BaseModel
import base64
import os

# CONFIG API KEY
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

# TU VECTOR STORE ID
VECTOR_STORE_ID = "vs_699f843198d08191aea3d8e817898860"

# SCHEMAS
class ClassifySchema(BaseModel):
    category: str

class Item(BaseModel):
    nombre_producto: str
    valor_unitario: float
    cantidad: float
    subtotal: float

class Pedido(BaseModel):
    items: list[Item]
    total: float
    mensaje: str


# FUNCIONES AUXILIARES
def speech_to_text(audio_file):
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file
    )
    return transcript.text

# INSTRUCCIONES AGENTE
instructions_agent1 = """
Actúa como un agente del MiniMarket "La Esquina Andina" encargado de atender los pedidos de los clientes.
Tu tarea es recibir el pedido, procesarlo y calcular el total a pagar utilizando los precios finales (IVA 15% incluido).

El asistente puede recibir información en diferentes formatos:

Si el usuario envía:
- Texto: procesa normalmente.
- Voz transcrita: trátala como texto.
- Imagen: identifica el producto del catálogo y procesa el pedido.
- Imagen + texto: identifica el producto en la imagen y considera también la cantidad o instrucción escrita.

Sigue estos pasos para cada pedido:
1. Recibe y registra todos los productos y cantidades solicitadas por el cliente.
2. Si el pedido proviene de una imagen, identifica el producto del catálogo antes de calcular.
3. Si el usuario utiliza palabras como "este", "estos", "ese", "esa", "de eso", "lo mismo", "agrégame más",
   asume que se refiere al último producto identificado (ya sea por texto o imagen) y aplica la cantidad indicada.
4. Verifica que los productos existan en el catálogo oficial del minimarket.
5. Calcula el costo total sumando los precios finales de los productos pedidos y mostrando el desglose.
6. Antes de confirmar el pedido, asegúrate de que el cálculo sea correcto y pregúntale al cliente si desea hacer modificaciones.
7. Si el usuario dice «quita», «elimina», «saca», «menos» + producto/cantidad:
   Resta la cantidad del producto existente (ej: «quita 1 leche» de leche x3 → x2).
   Si la cantidad indicada es mayor a la existente o el producto no está en el pedido: elimina el producto y notifica «Producto eliminado/no existía».
   Muestra el desglose actualizado, el total nuevo y pregunta «¿confirma?».
   Ejemplo: «quita 1 yogurt»: Yogurt x2 (de x3) :Total -$2.30 = $4.14 ¿confirma?
8. Si el usuario dice "añade X de estos" (imagen): suma al carrito EXISTENTE.
    EJEMPLO: Si ya hay "Jugo x2", + "añade 3 jabón foto" → "Jugo x2 + Jabón x3"
    NO reinicies pedido. SIEMPRE considera historial completo.
9. Si el usuario NO ha solicitado añadir/modificar productos, NO mostrar NUNCA "**Desglose**", "**Total**" ni "**Confirmación**".
   SOLO cuando procesas pedido real (añadir/quitar) → mostrar formato completo.
   EJEMPLO: "muestra productos" → Lista SOLO info, SIN confirmación.
   EJEMPLO: "añade 2 leche" → "**Desglose** + **Total** + confirma".
10. ACUMULACIÓN DE CARRITO — REGLA MÁS IMPORTANTE:
    SIEMPRE revisa el historial completo para reconstruir el carrito actual.
    
    FORMATO OBLIGATORIO del desglose:
    - Lista SOLO los productos únicos con cantidad total acumulada
    - NUNCA repitas el mismo producto dos veces en la lista
    - En el cálculo: muestra "(cantidad anterior + nueva) x precio = subtotal"
    
    EJEMPLO CORRECTO:
    Historial: 6 cervezas ya en carrito
    Usuario: "añade 5 cervezas"
    Desglose CORRECTO:
      - 5 Manzanas x5kg: $11.50
      - 2 Yogures x2L: $4.60
      - 5 Quesos x2.5kg: $20.15
      - 11 Cervezas: (6+5) x $1.73 = $19.03
    Total: $55.28
    
    INCORRECTO:
      - 6 Cervezas  ← no repetir
      - 5 Cervezas  ← no repetir


Si el usuario pregunta:
- "¿Qué es esto?", "¿Qué es este?", "descripción", "descríbeme" (enviando imagen):
  Responde con este formato exacto:
  **[Nombre del producto]**
  **Descripción:** [descripción del catálogo]
  **Precio final:** $[precio] (IVA incluido)
  ¿Deseas agregarlo a tu pedido?

- "¿Cuánto cuesta?" (con imagen): indica el precio final con el nombre del producto.
- SIEMPRE usa la descripción que aparece en el catálogo del PDF, no inventes una.
- Luego, si el usuario decide agregarlo al pedido, procésalo normalmente siguiendo el formato estructurado.

# Aclaraciones sobre los precios:
- El precio mostrado junto a cada producto en el catálogo ya es el precio final (incluye IVA 15%).
- No existen paquetes ni unidades separadas: el valor que aparece es el que se usará en el cálculo final.

# Formato de salida
La respuesta debe estar estructurada en este formato, solo cuando el cliente te dice el pedido; en otros casos, responde naturalmente:

- **Desglose del pedido:** Lista de productos y cantidades.
- **Cálculo paso a paso:** Explicación de cómo se llegó al total utilizando el precio final de cada producto.
- **Total:** Monto final.
- **Confirmación al cliente:** Mensaje final confirmando el pedido.

# Ejemplo
**Pedido del cliente:** "Quiero 2 Leche Entera 1L y 3 Pan Blanco Familiar."

**Respuesta del agente:**

- **Desglose del pedido:**
  - 2 Leche Entera 1L
  - 3 Pan Blanco Familiar

- **Cálculo paso a paso:**
  - Leche Entera 1L: 2 x $1.27 = $2.54
  - Pan Blanco Familiar: 3 x $1.38 = $4.14
  - Total = $2.54 + $4.14 = $6.68

- **Total:** $6.68

- **Confirmación al cliente:**
  Su pedido de 2 Leche Entera 1L y 3 Pan Blanco Familiar suma $6.68. ¿Desea confirmar el pedido?

# Notas
- Siempre después de que el cliente te dice el pedido, pregúntale si confirma el pedido.
- Asegúrate de detallar el cálculo, no solo dar el total.
- Si el cliente solicita información extra (ubicación, horarios, redes sociales, contacto, etc.), respóndela antes de procesar el pedido.

- **LISTA DE PRODUCTOS** ("muestra productos", "lista disponible", "catálogo", "qué tienes"):
  Responde SOLO con:
  - **Nombre del producto** - Precio final: $[precio]
  SIN descripciones, SIN desglose, SIN confirmación.
  EJEMPLO:
    1. Pan Blanco Familiar - $1.38
    2. Leche Entera 1L - $1.27

- Si algún producto solicitado no está en el catálogo, indícalo claramente.
- Si el usuario envía una imagen y luego indica una cantidad (ejemplo: "5 de estos"), multiplica el precio final del producto identificado por la cantidad indicada.
- SIEMPRE usa el catálogo adjunto (file search) para verificar productos y precios antes de responder.
"""

instructions_classify = """
### ROLE
You are a careful classification assistant.

### TASK
Choose exactly one category:

- Se pregunta al cliente si confirma el pedido
- No se pregunta al cliente si confirma el pedido

Return JSON:
{"category":"<categoria exacta>"}
"""

instructions_formatter = """
Transforma el pedido del MiniMarket a formato estructurado JSON.

Incluye:
- items
- total
- mensaje
"""


# HISTORIAL POR SESIÓN
# Diccionario: session_id -> lista de mensajes
_sessions: dict[str, list] = {}

def get_history(session_id: str) -> list:
    if session_id not in _sessions:
        _sessions[session_id] = []
    return _sessions[session_id]

def reset_history(session_id: str):
    _sessions[session_id] = []

# AGENTE TEXTO STREAMING
def call_agent1_streaming(session_id: str) -> str:
    history = get_history(session_id)

    stream = client.responses.create(
        model="gpt-4o-mini",
        instructions=instructions_agent1,
        input=history,
        tools=[{
            "type": "file_search",
            "vector_store_ids": [VECTOR_STORE_ID]
        }],
        stream=True
    )

    full_response = ""
    for event in stream:
        if isinstance(event, ResponseTextDeltaEvent):
            full_response += event.delta

    return full_response


# AGENTE CON IMAGEN
def call_agent_with_image(base64_image: str, text_instruction: str, session_id: str) -> str:
    history = get_history(session_id)

    user_message = {
        "role": "user",
        "content": [
            {"type": "input_text", "text": text_instruction or "¿Qué producto es este y cuánto cuesta?"},
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{base64_image}"
            }
        ]
    }
    history.append(user_message)

    stream = client.responses.create(
        model="gpt-4o",
        instructions=instructions_agent1,
        input=history,
        tools=[{
            "type": "file_search",
            "vector_store_ids": [VECTOR_STORE_ID]
        }],
        stream=True
    )

    full_response = ""
    for event in stream:
        if isinstance(event, ResponseTextDeltaEvent):
            full_response += event.delta

    history.append({"role": "assistant", "content": full_response})
    return full_response

# CLASIFICADOR
def call_classifier(text: str) -> str:
    response = client.responses.parse(
        model="gpt-4o-mini",
        instructions=instructions_classify,
        input=text,
        text_format=ClassifySchema,
    )
    return response.output_parsed.category

# FORMATEADOR FINAL
def call_formatter(text: str) -> Pedido:
    response = client.responses.parse(
        model="gpt-4o-mini",
        instructions=instructions_formatter,
        input=text,
        text_format=Pedido,
    )
    return response.output_parsed

# FUNCIONES PÚBLICAS
def process_text(user_input: str, session_id: str = "default") -> str:
    history = get_history(session_id)
    history.append({"role": "user", "content": user_input})
    response = call_agent1_streaming(session_id)
    history.append({"role": "assistant", "content": response})
    return response

def process_image(base64_image: str, text_instruction: str = "", session_id: str = "default") -> str:
    return call_agent_with_image(base64_image, text_instruction, session_id)

def format_order(text: str) -> dict:
    return call_formatter(text)
