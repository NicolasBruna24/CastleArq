# Copyright 2026 Nicolas Bruna
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contrato estructural mínimo de identidad de runtime.

Un ``RuntimeIdentity`` expone únicamente los datos necesarios para
identificar un runtime en la capa de evaluación estricta (B9.8/B9.9/B9.15):
el nombre canónico y los nombres de compatibilidad alternativos. No expone
ningún atributo de capacidad ejecutable (ruta del binario, backends,
formatos, versión, disponibilidad), que pertenece al dominio de ejecución.

``RuntimeCapability`` cumple este contrato estructural sin modificaciones,
porque ya declara ``name`` y ``compatibility_names``.
"""

from __future__ import annotations

from typing import Protocol


class RuntimeIdentity(Protocol):
    """Identidad mínima de un runtime para la resolución de conocimiento.

    La capa de evaluación (``resolve_runtime``, ``build_evaluation_context``,
    ``evaluate_strict``, ``compose_evaluation``) requiere únicamente este
    contrato. Cualquier objeto que exponga ``name`` y
    ``compatibility_names`` es aceptado como identidad de runtime, sin
    necesidad de implementar ``RuntimeCapability`` ni de ser un runtime CLI
    detectable.
    """

    name: str
    compatibility_names: tuple[str, ...]
