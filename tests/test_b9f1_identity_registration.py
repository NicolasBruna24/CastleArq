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

"""CA-08.16-B9-F1: registro y resolución de identidad de modelos importados.

Verifica que un modelo GGUF importado localmente (no catalogado) pueda
registrar un model_id arbitrario mediante
``identity_admission.register`` y que dicho registro sea consistente con
``admitted_models.describe``, sin modificar ``model_catalog.py`` y sin
autorizar ejecución.

El registro se redirige a directorios temporales mediante
``CASTLEARQ_IDENTITY_REGISTRY_ROOT`` y
``CASTLEARQ_ADMITTED_MODELS_ROOT`` para no tocar el registro real del
usuario.
"""

import os
import tempfile
import unittest

from castlearq import admitted_models as am
from castlearq.identity_admission import (
    IDENTITY_REGISTRY_ROOT_ENV,
    lookup,
    register,
)
from castlearq.model_identity import (
    derive_model_id,
    logical_model_id,
    resolve_admitted_model_id,
)

#: Repositorio sin entrada curada (no está en SOURCE_REPOSITORY_TO_MODEL_ID).
UNKNOWN_REPOSITORY = "owner/repository"
UNKNOWN_SOURCE = "local"

#: model_id arbitrario (no derivado) que un operador quiera asignar a un GGUF
#: importado localmente.
IMPORTED_MODEL_ID = "llama-3.2-3b-instruct"


class _RegistryRedirect(unittest.TestCase):
    """Base que redirige ambos registros (identidad y admitidos) a temporales."""

    def setUp(self):
        self._prev_id = os.environ.get(IDENTITY_REGISTRY_ROOT_ENV)
        self._prev_am = os.environ.get("CASTLEARQ_ADMITTED_MODELS_ROOT")
        self._dir = tempfile.TemporaryDirectory()
        os.environ[IDENTITY_REGISTRY_ROOT_ENV] = self._dir.name
        os.environ["CASTLEARQ_ADMITTED_MODELS_ROOT"] = self._dir.name
        self.addCleanup(self._restore)

    def _restore(self):
        self._dir.cleanup()
        if self._prev_id is None:
            os.environ.pop(IDENTITY_REGISTRY_ROOT_ENV, None)
        else:
            os.environ[IDENTITY_REGISTRY_ROOT_ENV] = self._prev_id
        if self._prev_am is None:
            os.environ.pop("CASTLEARQ_ADMITTED_MODELS_ROOT", None)
        else:
            os.environ["CASTLEARQ_ADMITTED_MODELS_ROOT"] = self._prev_am


class RegistrationLookupTests(_RegistryRedirect):
    """Registro forward-only de identidades arbitrarias (B9-F1 alcance)."""

    def test_register_and_lookup_arbitrary_model_id(self):
        """register acepta cualquier model_id y lookup lo devuelve."""
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)

        self.assertEqual(
            lookup(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY), IMPORTED_MODEL_ID
        )

    def test_register_is_idempotent_for_identical_triple(self):
        """Re-registrar la misma triple no cambia el registro."""
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)
        before = None
        from castlearq.identity_admission import registry_path

        before = registry_path().read_bytes()
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)

        self.assertEqual(registry_path().read_bytes(), before)

    def test_register_different_identity_for_same_locator_fails(self):
        """Mismo locator con distinto model_id se rechaza (fail closed)."""
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)

        from castlearq.identity_admission import IdentityAdmissionError

        with self.assertRaises(IdentityAdmissionError):
            register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, "otro-modelo")

        self.assertEqual(
            lookup(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY), IMPORTED_MODEL_ID
        )

    def test_register_same_identity_different_locator_fails(self):
        """Un model_id no puede vincularse a dos locator distintos."""
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)

        from castlearq.identity_admission import IdentityAdmissionError

        with self.assertRaises(IdentityAdmissionError):
            register(UNKNOWN_SOURCE, "otro/repositorio", IMPORTED_MODEL_ID)

    def test_lookup_absent_locator_returns_none(self):
        """Un locator sin registro devuelve None (no se fabrica identidad)."""
        self.assertIsNone(lookup(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY))


class DescribeWithPersistedIdentityTests(_RegistryRedirect):
    """describe valida consistencia contra el registro persistido (B9-F1)."""

    def test_describe_accepts_registered_model_id(self):
        """describe acepta un model_id registrado previamente."""
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)

        rec = am.describe(
            IMPORTED_MODEL_ID,
            UNKNOWN_SOURCE,
            UNKNOWN_REPOSITORY,
            architecture="llama",
            format="GGUF",
        )

        self.assertEqual(rec.model_id, IMPORTED_MODEL_ID)
        self.assertEqual(rec.source, UNKNOWN_SOURCE)
        self.assertEqual(rec.repository, UNKNOWN_REPOSITORY)
        self.assertEqual(rec.accepted.architecture, "llama")
        self.assertEqual(rec.accepted.format, "GGUF")

    def test_describe_rejects_unregistered_model_id(self):
        """describe rechaza un model_id no registrado ni derivable."""
        from castlearq.admitted_models import AdmittedModelError

        with self.assertRaises(AdmittedModelError):
            am.describe(IMPORTED_MODEL_ID, UNKNOWN_SOURCE, UNKNOWN_REPOSITORY)

    def test_describe_rejects_mismatched_registered_model_id(self):
        """describe rechaza un model_id que no coincide con el registrado."""
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)

        from castlearq.admitted_models import AdmittedModelError

        with self.assertRaises(AdmittedModelError):
            am.describe("otro-modelo", UNKNOWN_SOURCE, UNKNOWN_REPOSITORY)

    def test_describe_registered_then_resolve(self):
        """Tras registrar y describir, resolve recupera el modelo admitido."""
        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)
        rec = am.describe(
            IMPORTED_MODEL_ID,
            UNKNOWN_SOURCE,
            UNKNOWN_REPOSITORY,
            architecture="llama",
            format="GGUF",
        )

        shown = am.resolve(IMPORTED_MODEL_ID)

        self.assertIsNotNone(shown)
        self.assertEqual(shown.model_id, IMPORTED_MODEL_ID)
        self.assertEqual(shown.source, UNKNOWN_SOURCE)
        self.assertEqual(shown.repository, UNKNOWN_REPOSITORY)


class CuratedAndDerivedStillWorkTests(_RegistryRedirect):
    """Regresión: describe sigue funcionando para curados y derivados sin registro."""

    def test_describe_curated_model_without_registration(self):
        """Un model_id curado puede describirse sin registro previo."""
        repo = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
        expected = "qwen2.5-coder-7b-instruct"

        self.assertEqual(
            logical_model_id(UNKNOWN_SOURCE.replace("local", "huggingface"), repo),
            expected,
        )

        rec = am.describe(
            expected,
            "huggingface",
            repo,
            architecture="qwen2.5",
            format="GGUF",
        )
        self.assertEqual(rec.model_id, expected)

    def test_describe_derived_model_without_registration(self):
        """Un model_id derivado puede describirse sin registro previo."""
        derived = derive_model_id(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY)

        rec = am.describe(
            derived, UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, architecture="llama"
        )
        self.assertEqual(rec.model_id, derived)

    def test_resolve_admitted_model_id_uses_curated_then_derived(self):
        """resolve_admitted_model_id: curado primero, derivado después."""
        repo = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
        self.assertEqual(
            resolve_admitted_model_id("huggingface", repo),
            "qwen2.5-coder-7b-instruct",
        )
        self.assertEqual(
            resolve_admitted_model_id(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY),
            derive_model_id(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY),
        )


class NoExecutionAuthorizationTests(_RegistryRedirect):
    """Fail-closed: el registro de identidad no autoriza ejecución."""

    def test_register_does_not_touch_admission_or_gate(self):
        """Registrar una identidad no importa módulos de ejecución/admisión.

        Esta prueba verifica estáticamente que el módulo de registro de
        identidad no acopla B9.10/B9.19/B9.78 ni la API de ejecución.
        """
        import ast
        import inspect

        import castlearq.identity_admission as admission

        tree = ast.parse(inspect.getsource(admission))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)

        # Solo stdlib y model_identity están permitidos.
        forbidden = {
            "api",
            "execution_preparation",
            "execution_flow",
            "evaluation_policy",
            "evaluation_admission",
            "admission",
            "execute_model",
            "run_service",
        }
        self.assertFalse(imported & forbidden)

    def test_register_only_writes_identity_registry(self):
        """register solo escribe identity-admission.json, no admitted-models.json."""
        import json

        register(UNKNOWN_SOURCE, UNKNOWN_REPOSITORY, IMPORTED_MODEL_ID)

        from castlearq.identity_admission import registry_path as id_path

        id_payload = json.loads(id_path().read_text())
        self.assertIn("identities", id_payload)
        self.assertEqual(
            id_payload["identities"][json.dumps(
                [UNKNOWN_SOURCE, UNKNOWN_REPOSITORY], separators=(",", ":")
            )]["model_id"],
            IMPORTED_MODEL_ID,
        )

        # admitted-models.json no debe crearse por el solo registro de identidad.
        from castlearq.admitted_models import admitted_models_path

        self.assertFalse(admitted_models_path().exists())


if __name__ == "__main__":
    unittest.main()
