import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from fastapi.testclient import TestClient
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, RDF

from app.core.config import Settings
from app.domain.extraction import (
    DraftValidationResult,
    ExtractionNormalization,
    ExtractionResultNotFoundError,
    ExtractionRunResult,
    ExtractionRunState,
    RoutedEvidenceContext,
)
from app.domain.profiles import (
    DocumentExportError,
    _list_terms,
    canonical_jsonld,
    export_profile_document,
    generate_profile_artifacts,
)
from app.services.profile_service import ProfileService
from app.services.workflow_service import WorkflowService
from infra.filesystem_extraction_output_repository import FileSystemExtractionOutputRepository
from infra.filesystem_profile_repository import FileSystemProfileRepository
from test_extraction_api_routing import make_test_client
from test_extraction_profiles import make_artifacts


PROV = Namespace("http://www.w3.org/ns/prov#")
SCHEMA = Namespace("http://schema.org/")
QUDT = Namespace("http://qudt.org/schema/qudt/")

NESTED_PROFILE_SCHEMA = """
id: https://example.org/nested-profile
name: nested_profile
imports:
  - linkml:types
prefixes:
  linkml: https://w3id.org/linkml/
  ex: https://example.org/
  prov: http://www.w3.org/ns/prov#
  dcat: http://www.w3.org/ns/dcat#
default_prefix: ex
default_range: string
slots:
  id:
    identifier: true
    range: uriorcurie
  title:
    required: true
  was_generated_by:
    slot_uri: prov:wasGeneratedBy
    range: Activity
    multivalued: true
    inlined_as_list: true
classes:
  Dataset:
    class_uri: dcat:Dataset
    slots:
      - id
      - title
      - was_generated_by
  Activity:
    class_uri: prov:Activity
    slots:
      - id
      - title
""".strip()


def make_nested_artifacts():
    return generate_profile_artifacts(
        identifier="nested-profile",
        source_schema=NESTED_PROFILE_SCHEMA,
        source="nested.yaml",
        source_type="upload",
        schema_file_name="nested.yaml",
        target_class="Dataset",
        version="2.0.0",
    )


NESTED_DOCUMENT = {
    "id": "pkg:dataset",
    "title": "Dataset",
    "was_generated_by": [
        {"id": "pkg:activity:dataset-generation", "title": "Generation"},
        {"id": "https://example.org/activity/2", "title": "Second"},
    ],
}

# Only slots of the tiny test profile: its SHACL shapes are closed.
DOCUMENT = {
    "title": "Katalysator-Datensatz für CO₂-Reduktion",
    "description": None,
    "type": "Dataset",
    "unit": "mol/L",
}


class ExportProfileDocumentTests(unittest.TestCase):
    def setUp(self):
        self.artifacts = make_artifacts()

    def _export(self, document=DOCUMENT):
        return export_profile_document(
            document=document,
            jsonld_context=self.artifacts.jsonld_context,
            target_class="Dataset",
        )

    def test_all_formats_are_produced(self):
        export = self._export()

        self.assertEqual(export.errors, {})
        self.assertEqual(set(export.contents), {"json", "yaml", "jsonld", "ttl"})
        self.assertEqual(json.loads(export.contents["json"]), DOCUMENT)
        self.assertEqual(yaml.safe_load(export.contents["yaml"]), DOCUMENT)
        # allow_unicode / sort_keys=False keep the YAML readable and in document order.
        self.assertIn("CO₂", export.contents["yaml"])
        self.assertTrue(export.contents["yaml"].startswith("title:"))
        self.assertIn("@context", json.loads(export.contents["jsonld"]))

    def test_turtle_round_trips_with_same_triple_count_as_jsonld(self):
        export = self._export()

        turtle_graph = Graph().parse(data=export.contents["ttl"], format="turtle")
        jsonld_graph = Graph().parse(data=export.contents["jsonld"], format="json-ld")

        self.assertGreater(len(turtle_graph), 0)
        self.assertEqual(len(turtle_graph), export.triple_count)
        self.assertEqual(len(turtle_graph), len(jsonld_graph))
        self.assertTrue(turtle_graph.isomorphic(jsonld_graph))

    def test_blank_nodes_and_relative_ids_survive_jsonld_and_turtle(self):
        # Two @id-coerced terms for the same property made rdflib's compacting
        # serializer drop the nested blank node's triples.
        context = {
            "@context": {
                "@vocab": "https://example.org/",
                "id": "@id",
                "used": {"@id": "https://example.org/used", "@type": "@id"},
                "realized_plan": {"@id": "https://example.org/used", "@type": "@id"},
            }
        }
        export = export_profile_document(
            document={"id": "dataset-1", "realized_plan": {"title": "plan", "description": "d"}},
            jsonld_context=context,
            target_class="Dataset",
        )

        turtle_graph = Graph().parse(data=export.contents["ttl"], format="turtle")
        jsonld_graph = Graph().parse(data=export.contents["jsonld"], format="json-ld")
        # rdf:type Dataset (added by the export), used, plan title + description.
        self.assertEqual(export.triple_count, 4)
        self.assertEqual(len(jsonld_graph), export.triple_count)
        self.assertTrue(turtle_graph.isomorphic(jsonld_graph))
        self.assertIn("<urn:kglit4cat:document/dataset-1>", export.contents["ttl"])
        self.assertNotIn("file://", export.contents["ttl"])

    def test_jsonld_failure_keeps_json_and_yaml(self):
        with patch.object(Graph, "parse", side_effect=ValueError("broken JSON-LD")):
            export = self._export()

        self.assertEqual(set(export.contents), {"json", "yaml"})
        self.assertIn("broken JSON-LD", export.errors["jsonld"])
        self.assertIn("broken JSON-LD", export.errors["ttl"])


class SchemaAwareExportTests(unittest.TestCase):
    def setUp(self):
        self.artifacts = make_nested_artifacts()
        assert self.artifacts.shacl_shapes is not None
        self.shapes = Graph().parse(data=self.artifacts.shacl_shapes, format="turtle")

    def _export(self, document, *, json_schema=True):
        return export_profile_document(
            document=document,
            jsonld_context=self.artifacts.jsonld_context,
            target_class="Dataset",
            json_schema=self.artifacts.json_schema if json_schema else None,
            shacl_shapes=self.shapes,
            profile_identifier="nested-profile",
            profile_version="2.0.0",
        )

    def test_nested_objects_are_typed_and_local_ids_rebased(self):
        export = self._export(NESTED_DOCUMENT)

        graph = Graph().parse(data=export.contents["ttl"], format="turtle")
        local_activity = URIRef("urn:kglit4cat:document/pkg:activity:dataset-generation")
        self.assertIn((local_activity, RDF.type, PROV.Activity), graph)
        self.assertIn((URIRef("https://example.org/activity/2"), RDF.type, PROV.Activity), graph)
        self.assertIn(
            (URIRef("urn:kglit4cat:document/pkg:dataset"), PROV.wasGeneratedBy, local_activity),
            graph,
        )
        self.assertFalse(any(str(term).startswith("pkg:") for triple in graph for term in triple))
        self.assertTrue(graph.isomorphic(Graph().parse(data=export.contents["jsonld"], format="json-ld")))

    def test_valid_document_conforms_to_profile_shapes(self):
        export = self._export(NESTED_DOCUMENT)

        report = json.loads(export.contents["shacl"])
        self.assertEqual(
            (report["conforms"], report["violation_count"], report["profile_identifier"], report["profile_version"]),
            (True, 0, "nested-profile", "2.0.0"),
        )

    def test_shacl_violation_is_reported_without_blocking_other_formats(self):
        document = {**NESTED_DOCUMENT, "was_generated_by": [{"id": "pkg:activity:untitled"}]}

        export = self._export(document)

        report = export.shacl_report
        assert report is not None
        self.assertFalse(report.conforms)
        self.assertEqual(report.violation_count, 1)
        self.assertEqual(report.results[0].focus_node, "urn:kglit4cat:document/pkg:activity:untitled")
        self.assertTrue((report.results[0].result_path or "").endswith("title"))
        self.assertEqual(report.results[0].severity, "Violation")
        self.assertTrue({"json", "yaml", "jsonld", "ttl", "shacl"} <= set(export.contents))

    def test_untyped_nested_nodes_are_reported_as_wrong_class(self):
        # Without schema-derived rdf:type the activity is never validated itself;
        # SHACL only sees that the value of prov:wasGeneratedBy is not a prov:Activity.
        export = self._export(NESTED_DOCUMENT, json_schema=False)

        report = export.shacl_report
        assert report is not None
        self.assertFalse(report.conforms)
        self.assertEqual({item.constraint for item in report.results}, {"ClassConstraintComponent"})
        self.assertEqual({item.result_path for item in report.results}, {"prov:wasGeneratedBy"})

    def test_nodes_without_id_get_stable_positional_iris(self):
        document = {"id": "pkg:dataset", "title": "Dataset", "was_generated_by": [{"title": "Generation"}]}

        first = self._export(document)
        second = self._export(document)

        for export_format in ("jsonld", "ttl", "shacl"):
            self.assertEqual(first.contents[export_format], second.contents[export_format], export_format)
        graph = Graph().parse(data=first.contents["ttl"], format="turtle")
        activity = URIRef("urn:kglit4cat:document/genid/pkg:dataset/was_generated_by/0")
        self.assertIn((activity, RDF.type, PROV.Activity), graph)
        self.assertNotIn("well-known/genid", first.contents["ttl"])

    def test_exports_are_identical_across_processes(self):
        # Graph iteration order depends on the hash seed, so compare two processes.
        script = (
            "import json, sys\n"
            "sys.path[:0] = ['.', 'tests']\n"
            "from rdflib import Graph\n"
            "from app.domain.profiles import export_profile_document\n"
            "from test_document_exports import NESTED_DOCUMENT, make_nested_artifacts\n"
            "a = make_nested_artifacts()\n"
            "e = export_profile_document(document=NESTED_DOCUMENT, jsonld_context=a.jsonld_context,"
            " target_class='Dataset', json_schema=a.json_schema,"
            " shacl_shapes=Graph().parse(data=a.shacl_shapes, format='turtle'))\n"
            "print(json.dumps({k: e.contents[k] for k in ('jsonld', 'ttl', 'shacl')}))\n"
        )
        backend_dir = Path(__file__).resolve().parents[1]
        outputs = [
            subprocess.run(
                [sys.executable, "-W", "ignore", "-c", script],
                cwd=backend_dir,
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            for seed in ("1", "2")
        ]
        self.assertEqual(outputs[0], outputs[1])

    def test_canonical_jsonld_sorts_sets_but_keeps_lists(self):
        document = {
            "@context": {"steps": {"@id": "ex:steps", "@container": "@list"}, "z": "ex:z"},
            "@graph": [{"id": "b", "keyword": ["y", "x"]}, {"id": "a", "steps": ["2", "1"]}],
        }

        canonical = canonical_jsonld(document, _list_terms(document["@context"]))

        self.assertEqual(canonical["@context"], document["@context"])
        self.assertEqual([node["id"] for node in canonical["@graph"]], ["a", "b"])
        self.assertEqual(canonical["@graph"][1]["keyword"], ["x", "y"])
        self.assertEqual(canonical["@graph"][0]["steps"], ["2", "1"])

    def test_document_without_root_id_gets_stable_root_iri(self):
        export = self._export({"title": "Dataset"})

        self.assertIn("<urn:kglit4cat:document/genid/document>", export.contents["ttl"])

    def test_ids_with_whitespace_are_percent_encoded_instead_of_dropped(self):
        # rdflib drops a node whose id contains a space, and for the root node
        # everything nested in it, which once exported an empty graph.
        document = {
            "id": "pkg dataset",
            "title": "Dataset",
            "was_generated_by": [{"id": "pkg activity", "title": "Generation"}, {"title": "Unnamed"}],
        }

        export = self._export(document)

        graph = Graph().parse(data=export.contents["ttl"], format="turtle")
        dataset = URIRef("urn:kglit4cat:document/pkg%20dataset")
        activity = URIRef("urn:kglit4cat:document/pkg%20activity")
        unnamed = URIRef("urn:kglit4cat:document/genid/pkg%20dataset/was_generated_by/1")
        self.assertIn((dataset, PROV.wasGeneratedBy, activity), graph)
        self.assertIn((activity, RDF.type, PROV.Activity), graph)
        self.assertIn((dataset, PROV.wasGeneratedBy, unnamed), graph)
        self.assertTrue(graph.isomorphic(Graph().parse(data=export.contents["jsonld"], format="json-ld")))
        # JSON and YAML keep the document as generated.
        self.assertEqual(json.loads(export.contents["json"])["id"], "pkg dataset")

    def test_graph_dropped_by_rdflib_is_an_export_error_not_a_conforming_report(self):
        with patch("app.domain.profiles.encode_iri_unsafe_ids", side_effect=lambda *, document, id_keys: document):
            export = self._export({"id": "pkg dataset", "title": "Dataset"})

        self.assertIn("produced no RDF triples", export.errors["jsonld"])
        self.assertIn("produced no RDF triples", export.errors["ttl"])
        self.assertIn("produced no RDF triples", export.errors["shacl"])
        self.assertIsNone(export.shacl_report)
        self.assertEqual(set(export.contents), {"json", "yaml"})

    def test_broken_shapes_only_cost_the_shacl_report(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = FileSystemProfileRepository(Path(directory))
            repository.save_profile(self.artifacts)
            (Path(directory) / "nested-profile" / "shacl_shapes.ttl").write_text("not turtle {", encoding="utf-8")

            export = ProfileService(repository).export_document_formats(
                identifier="nested-profile",
                document=NESTED_DOCUMENT,
            )

        self.assertEqual(set(export.contents), {"json", "yaml", "jsonld", "ttl"})
        self.assertTrue(export.errors["shacl"].startswith("SHACL shapes unavailable"))
        self.assertIsNone(export.shacl_report)

    def test_profile_registration_survives_shacl_generation_failure(self):
        with patch("app.domain.profiles.generate_shacl_shapes", side_effect=RuntimeError("gen-shacl crashed")):
            artifacts = make_nested_artifacts()

        self.assertIsNone(artifacts.shacl_shapes)
        self.assertIn("Dataset", artifacts.json_schema["$defs"])

    def test_profile_registration_stores_shapes_and_legacy_profiles_get_them_lazily(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = FileSystemProfileRepository(Path(directory))
            repository.save_profile(self.artifacts)
            shapes_file = Path(directory) / "nested-profile" / "shacl_shapes.ttl"
            self.assertTrue(shapes_file.exists())

            shapes_file.unlink()
            service = ProfileService(repository)
            graph = service.load_shacl_shape_graph("nested-profile")

            self.assertTrue(shapes_file.exists())
            self.assertGreater(len(graph), 0)
            self.assertIs(service.load_shacl_shape_graph("nested-profile"), graph)


# Mirrors dca-ap-plus: DefinedTerm renames title via slot_usage and has a
# uriorcurie attribute; unit is an IRI slot (class range) like qudt:unit.
TERM_PROFILE_SCHEMA = """
id: https://example.org/term-profile
name: term_profile
imports:
  - linkml:types
prefixes:
  linkml: https://w3id.org/linkml/
  ex: https://example.org/
  dcat: http://www.w3.org/ns/dcat#
  dcterms: http://purl.org/dc/terms/
  schema: http://schema.org/
  qudt: http://qudt.org/schema/qudt/
default_prefix: ex
default_range: string
slots:
  id:
    identifier: true
    range: uriorcurie
  title:
    slot_uri: dcterms:title
  type:
    slot_uri: dcterms:type
    range: DefinedTerm
    inlined: true
  unit:
    slot_uri: qudt:unit
    range: DefinedTerm
    multivalued: true
classes:
  Dataset:
    class_uri: dcat:Dataset
    slots:
      - id
      - title
      - type
      - unit
  DefinedTerm:
    class_uri: schema:DefinedTerm
    slots:
      - id
      - title
    slot_usage:
      title:
        slot_uri: schema:name
    attributes:
      from_CV:
        slot_uri: schema:inDefinedTermSet
        range: uriorcurie
""".strip()

TERM_DOCUMENT = {
    "id": "pkg:dataset",
    "title": "Dataset",
    "type": {
        "id": "https://w3id.org/voc4cat/0000123",
        "title": "catalysis",
        "from_CV": "https://w3id.org/voc4cat/",
    },
}


def make_term_artifacts():
    return generate_profile_artifacts(
        identifier="term-profile",
        source_schema=TERM_PROFILE_SCHEMA,
        source="term.yaml",
        source_type="upload",
        schema_file_name="term.yaml",
        target_class="Dataset",
        version="1.0.0",
    )


class IriSlotExportTests(unittest.TestCase):
    def setUp(self):
        self.artifacts = make_term_artifacts()
        assert self.artifacts.shacl_shapes is not None
        self.shapes = Graph().parse(data=self.artifacts.shacl_shapes, format="turtle")

    def _export(self, document):
        return export_profile_document(
            document=document,
            jsonld_context=self.artifacts.jsonld_context,
            target_class="Dataset",
            json_schema=self.artifacts.json_schema,
            shacl_shapes=self.shapes,
        )

    def test_context_follows_class_specific_slot_uris_and_iri_ranges(self):
        context = self.artifacts.jsonld_context["@context"]

        self.assertEqual(context["DefinedTerm"]["@context"]["title"]["@id"], "schema:name")
        self.assertEqual(context["title"]["@id"], "dcterms:title")
        self.assertEqual(context["from_CV"]["@type"], "@id")

    def test_defined_term_conforms_to_its_closed_shape(self):
        # gen-jsonld-context exported DefinedTerm.title as dcterms:title and
        # from_CV as an xsd:anyURI literal; the closed shape rejected both.
        export = self._export(TERM_DOCUMENT)

        graph = Graph().parse(data=export.contents["ttl"], format="turtle")
        term = URIRef("https://w3id.org/voc4cat/0000123")
        self.assertIn((term, SCHEMA.name, Literal("catalysis")), graph)
        self.assertIn((term, SCHEMA.inDefinedTermSet, URIRef("https://w3id.org/voc4cat/")), graph)
        self.assertIn((URIRef("urn:kglit4cat:document/pkg:dataset"), DCTERMS.title, Literal("Dataset")), graph)
        self.assertNotIn((term, DCTERMS.title, Literal("catalysis")), graph)
        report = export.shacl_report
        assert report is not None
        self.assertEqual((report.conforms, report.violation_count), (True, 0), report.results)
        self.assertTrue(graph.isomorphic(Graph().parse(data=export.contents["jsonld"], format="json-ld")))

    def test_free_text_in_iri_slots_stays_a_literal(self):
        # An ungrounded unit was resolved against the document base: "m^2/g"
        # broke the Turtle export and values with spaces collapsed onto the base IRI.
        units = ["m^2/g", "relative pressure (p/p0)", "nm", "http://qudt.org/vocab/unit/NanoM"]
        export = self._export({**TERM_DOCUMENT, "unit": units})

        self.assertEqual(export.errors, {})
        graph = Graph().parse(data=export.contents["ttl"], format="turtle")
        dataset = URIRef("urn:kglit4cat:document/pkg:dataset")
        self.assertEqual(
            set(graph.objects(dataset, QUDT.unit)),
            {Literal("m^2/g"), Literal("relative pressure (p/p0)"), Literal("nm"), URIRef("http://qudt.org/vocab/unit/NanoM")},
        )
        self.assertNotIn(URIRef("urn:kglit4cat:document/"), set(graph.all_nodes()))
        self.assertTrue(graph.isomorphic(Graph().parse(data=export.contents["jsonld"], format="json-ld")))
        # The ungrounded values are reported, not silently accepted.
        report = export.shacl_report
        assert report is not None
        self.assertIn("nm", {item.value for item in report.results})
        self.assertEqual(json.loads(export.contents["json"])["unit"], units)

    def test_references_to_document_nodes_stay_iris(self):
        context = {
            "@context": {
                "@vocab": "https://example.org/",
                "id": "@id",
                "used": {"@id": "https://example.org/used", "@type": "@id"},
            }
        }
        document = {
            "id": "pkg:dataset",
            "sample": [{"id": "sample 1", "title": "Sample"}],
            "used": ["sample 1", "pkg:entity:other", "https://example.org/x^y", "free text"],
        }

        export = export_profile_document(document=document, jsonld_context=context, target_class="Dataset")

        graph = Graph().parse(data=export.contents["ttl"], format="turtle")
        self.assertEqual(
            set(graph.objects(URIRef("urn:kglit4cat:document/pkg:dataset"), URIRef("https://example.org/used"))),
            {
                URIRef("urn:kglit4cat:document/sample%201"),
                URIRef("urn:kglit4cat:document/pkg:entity:other"),
                URIRef("https://example.org/x%5Ey"),
                Literal("free text"),
            },
        )

    def test_stored_legacy_context_is_regenerated_and_persisted(self):
        legacy = self.artifacts.model_copy(update={"jsonld_context": {"@context": {"title": {"@id": "dcterms:title"}}}})
        with tempfile.TemporaryDirectory() as directory:
            repository = FileSystemProfileRepository(Path(directory))
            repository.save_profile(legacy)
            service = ProfileService(repository)

            context = service.load_jsonld_context("term-profile")

            self.assertEqual(context, self.artifacts.jsonld_context)
            self.assertEqual(repository.load_jsonld_context("term-profile"), self.artifacts.jsonld_context)
            self.assertIs(service.load_jsonld_context("term-profile"), context)

    def test_context_regeneration_failure_falls_back_to_stored_context(self):
        stored = {"@context": {"title": {"@id": "dcterms:title"}}}
        with tempfile.TemporaryDirectory() as directory:
            repository = FileSystemProfileRepository(Path(directory))
            repository.save_profile(self.artifacts.model_copy(update={"jsonld_context": stored}))
            with patch("app.services.profile_service.generate_jsonld_context", side_effect=RuntimeError("linkml")):
                context = ProfileService(repository).load_jsonld_context("term-profile")

            self.assertEqual(context, stored)
            self.assertEqual(repository.load_jsonld_context("term-profile"), stored)


class DocumentExportRepositoryTests(unittest.TestCase):
    def test_exports_are_written_indexed_and_stale_files_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = FileSystemExtractionOutputRepository(Path(directory))
            repo.save_document_exports(
                workflow_id="pkg",
                document_name="draft",
                exports={"yaml": "id: x\n", "jsonld": "{}", "ttl": "<a> <b> <c> ."},
                chat_model="gemma4:26b",
            )
            export_dir = Path(directory) / "pkg" / "result" / "semantic" / "gemma4_26b" / "export"
            self.assertEqual(
                sorted(path.name for path in export_dir.iterdir()),
                ["draft.jsonld", "draft.ttl", "draft.yaml"],
            )
            self.assertEqual((export_dir / "draft.yaml").read_text(encoding="utf-8"), "id: x\n")

            index = json.loads((Path(directory) / "pkg" / "artifact_index.json").read_text(encoding="utf-8"))
            entries = {entry["path"]: entry for entry in index["artifacts"]}
            entry = entries["result/semantic/gemma4_26b/export/draft.ttl"]
            self.assertEqual((entry["stage"], entry["strategy"], entry["model"]), ("result", "semantic", "gemma4_26b"))

            repo.save_document_exports(
                workflow_id="pkg",
                document_name="draft",
                exports={"yaml": "id: y\n", "jsonld": None, "ttl": None},
                chat_model="gemma4:26b",
            )
            self.assertEqual(sorted(path.name for path in export_dir.iterdir()), ["draft.yaml"])
            index = json.loads((Path(directory) / "pkg" / "artifact_index.json").read_text(encoding="utf-8"))
            self.assertNotIn(
                "result/semantic/gemma4_26b/export/draft.ttl",
                {entry["path"] for entry in index["artifacts"]},
            )

    def test_unknown_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = FileSystemExtractionOutputRepository(Path(directory))
            with self.assertRaises(ValueError):
                repo.save_document_exports(workflow_id="pkg", document_name="draft", exports={"xml": "<x/>"})

    def test_extraction_result_keeps_draft_file_ungrounded(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = FileSystemExtractionOutputRepository(Path(directory))
            repo.save_extraction_result(
                workflow_id="pkg",
                result=ExtractionRunResult(
                    generated_final_draft={"id": "grounded"},
                    generated_reconstructed_draft={"id": "draft"},
                    machine_evidence_context=RoutedEvidenceContext(),
                    draft_quality_state="imperfect_final_draft",
                    validation=DraftValidationResult(status="valid"),
                    chat_model="m",
                ),
            )

            self.assertEqual(repo.load_generated_final_draft("pkg", chat_model="m"), {"id": "draft"})

    def test_grounded_document_loads_and_stage_documents_are_cleared(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = FileSystemExtractionOutputRepository(Path(directory))
            with self.assertRaises(FileNotFoundError):
                repo.load_grounded_document("pkg", chat_model="m")
            repo.save_grounding_artifacts(
                workflow_id="pkg",
                vocab_queries=[],
                normalization=ExtractionNormalization(),
                grounded_document={"id": "grounded"},
                chat_model="m",
            )
            repo.save_curated_document(workflow_id="pkg", document={"id": "curated"}, chat_model="m")
            for name in ("draft", "grounded", "curated"):
                repo.save_document_exports(
                    workflow_id="pkg", document_name=name, exports={"yaml": f"id: {name}\n"}, chat_model="m"
                )
            self.assertEqual(repo.load_grounded_document("pkg", chat_model="m"), {"id": "grounded"})

            repo.clear_profile_stage_documents("pkg", chat_model="m")

            export_dir = Path(directory) / "pkg" / "result" / "semantic" / "m" / "export"
            self.assertEqual(sorted(path.name for path in export_dir.iterdir()), ["draft.yaml"])
            with self.assertRaises(FileNotFoundError):
                repo.load_grounded_document("pkg", chat_model="m")
            with self.assertRaises(FileNotFoundError):
                repo.load_curated_document("pkg", chat_model="m")
            index = json.loads((Path(directory) / "pkg" / "artifact_index.json").read_text(encoding="utf-8"))
            self.assertNotIn("result/semantic/m/export/grounded.yaml", {entry["path"] for entry in index["artifacts"]})


class DocumentExportServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        root = Path(self._directory.name)
        profile_repository = FileSystemProfileRepository(root / "profiles")
        profile_repository.save_profile(make_artifacts())
        self.output_dir = root / "output"
        self.repo = FileSystemExtractionOutputRepository(self.output_dir)
        self.service = WorkflowService(
            profile_service=ProfileService(profile_repository),
            settings=Settings(),
            output_repository=self.repo,
        )
        self.export_dir = self.output_dir / "pkg" / "result" / "semantic" / "m" / "export"

    def tearDown(self):
        self._directory.cleanup()

    def _state(self, **updates) -> ExtractionRunState:
        fields = {
            "profile_identifier": "test-profile",
            "chat_model": "m",
            "generated_final_draft": DOCUMENT,
            "generated_reconstructed_draft": DOCUMENT,
            **updates,
        }
        return ExtractionRunState(**fields)

    def test_persisting_state_writes_draft_and_curated_exports(self):
        curated = {**DOCUMENT, "title": "Curated title"}
        self.service._persist_state_artifacts("pkg", self._state(curated_document=curated))

        self.assertEqual(
            sorted(path.name for path in self.export_dir.iterdir()),
            [
                "curated.jsonld", "curated.shacl.json", "curated.ttl", "curated.yaml",
                "draft.jsonld", "draft.shacl.json", "draft.ttl", "draft.yaml",
            ],
        )
        self.assertEqual(
            yaml.safe_load((self.export_dir / "curated.yaml").read_text(encoding="utf-8"))["title"],
            "Curated title",
        )
        self.assertEqual(self.repo.load_extraction_warnings("pkg"), [])

    def test_export_failure_is_a_warning_not_an_error(self):
        self.repo.save_extraction_warnings(workflow_id="pkg", warnings=["existing warning"])
        # Load (and cache) the profile shapes before Graph.parse is broken below.
        self.service.profile_service.load_shacl_shape_graph("test-profile")
        with patch.object(Graph, "parse", side_effect=ValueError("broken JSON-LD")):
            self.service._persist_state_artifacts("pkg", self._state())
            # A second save must not duplicate the warning.
            self.service._persist_state_artifacts("pkg", self._state())

        self.assertEqual(sorted(path.name for path in self.export_dir.iterdir()), ["draft.yaml"])
        warnings = self.repo.load_extraction_warnings("pkg")
        self.assertEqual(warnings[0], "existing warning")
        self.assertEqual(len(warnings), 4)
        self.assertTrue(any("as jsonld failed" in warning and "broken JSON-LD" in warning for warning in warnings))
        self.assertTrue(any("as ttl failed" in warning for warning in warnings))
        self.assertTrue(any("as shacl failed" in warning for warning in warnings))
        # The JSON draft itself is still persisted.
        self.assertEqual(self.repo.load_generated_final_draft("pkg", chat_model="m"), DOCUMENT)

    def test_export_failure_warnings_clear_after_successful_export(self):
        self.repo.save_extraction_warnings(workflow_id="pkg", warnings=["existing warning"])
        self.service.profile_service.load_shacl_shape_graph("test-profile")
        with patch.object(Graph, "parse", side_effect=ValueError("broken JSON-LD")):
            self.service._persist_state_artifacts("pkg", self._state())
        self.assertGreater(len(self.repo.load_extraction_warnings("pkg")), 1)

        self.service._persist_state_artifacts("pkg", self._state())

        self.assertEqual(self.repo.load_extraction_warnings("pkg"), ["existing warning"])

    def test_caller_warning_list_receives_export_warnings_instead_of_file(self):
        untitled = {key: value for key, value in DOCUMENT.items() if key != "title"}
        self.repo.save_extraction_warnings(workflow_id="pkg", warnings=["file warning"])
        warnings = ["run warning"]

        self.service._persist_state_artifacts("pkg", self._state(curated_document=untitled), warnings=warnings)

        self.assertEqual(warnings[0], "run warning")
        self.assertEqual(len(warnings), 2)
        self.assertTrue(warnings[1].startswith("SHACL validation of curated document"))
        self.assertEqual(self.repo.load_extraction_warnings("pkg"), ["file warning"])

    def test_shacl_summary_warning_is_replaced_and_cleared(self):
        self.repo.save_extraction_warnings(workflow_id="pkg", warnings=["existing warning"])
        untitled = {key: value for key, value in DOCUMENT.items() if key != "title"}

        self.service._persist_state_artifacts("pkg", self._state(curated_document=untitled))
        self.service._persist_state_artifacts("pkg", self._state(curated_document=untitled))
        warnings = self.repo.load_extraction_warnings("pkg")
        shacl_warnings = [warning for warning in warnings if warning.startswith("SHACL validation of curated document")]
        self.assertEqual(warnings[0], "existing warning")
        self.assertEqual(len(shacl_warnings), 1)
        self.assertIn("test-profile 1.0.0: 1 violation(s)", shacl_warnings[0])
        report = json.loads((self.export_dir / "curated.shacl.json").read_text(encoding="utf-8"))
        self.assertFalse(report["conforms"])

        self.service._persist_state_artifacts("pkg", self._state(curated_document=DOCUMENT))
        self.assertEqual(self.repo.load_extraction_warnings("pkg"), ["existing warning"])
        report = json.loads((self.export_dir / "curated.shacl.json").read_text(encoding="utf-8"))
        self.assertTrue(report["conforms"])

    def test_ungrounded_draft_gets_shacl_report_but_no_warning(self):
        untitled = {key: value for key, value in DOCUMENT.items() if key != "title"}

        self.service._persist_state_artifacts("pkg", self._state(generated_reconstructed_draft=untitled))

        report = json.loads((self.export_dir / "draft.shacl.json").read_text(encoding="utf-8"))
        self.assertFalse(report["conforms"])
        self.assertEqual(self.repo.load_extraction_warnings("pkg"), [])

    def test_grounded_document_is_exported_with_shacl_warning_and_survives_state_persistence(self):
        grounded = {**DOCUMENT, "title": "Grounded"}
        untitled_grounded = {key: value for key, value in grounded.items() if key != "title"}
        state = self._state()

        warnings, superseded = self.service._persist_document_exports(
            "pkg", state, documents={"grounded": untitled_grounded}
        )

        self.assertEqual(len(warnings), 1)
        self.assertTrue(warnings[0].startswith("SHACL validation of grounded document"))
        self.assertIn("SHACL validation of grounded document", superseded)
        self.assertTrue((self.export_dir / "grounded.ttl").exists())
        grounded_ttl = (self.export_dir / "grounded.ttl").read_text(encoding="utf-8")

        # Persisting the run state (e.g. a curation action) exports the draft
        # and curated documents only and leaves the grounded export alone.
        self.service._persist_state_artifacts("pkg", self._state(curated_document=grounded))
        self.assertEqual((self.export_dir / "grounded.ttl").read_text(encoding="utf-8"), grounded_ttl)
        self.assertTrue((self.export_dir / "curated.ttl").exists())

    def _save_grounded(self, document):
        self.repo.save_grounding_artifacts(
            workflow_id="pkg",
            vocab_queries=[],
            normalization=ExtractionNormalization(),
            grounded_document=document,
            chat_model="m",
        )

    async def test_document_export_auto_prefers_curated_then_grounded_then_draft(self):
        state = self._state()
        self.repo.save_extraction_run_state(workflow_id="pkg", state=state, chat_model="m")
        self.service._persist_state_artifacts("pkg", state)

        stage, content = await self.service.get_document_export(data_package_id="pkg", export_format="yaml", chat_model="m")
        self.assertEqual(stage, "draft")
        self.assertEqual(yaml.safe_load(content), DOCUMENT)

        self._save_grounded({**DOCUMENT, "title": "Grounded"})
        stage, content = await self.service.get_document_export(data_package_id="pkg", export_format="yaml", chat_model="m")
        self.assertEqual((stage, yaml.safe_load(content)["title"]), ("grounded", "Grounded"))

        self.repo.save_curated_document(workflow_id="pkg", document={**DOCUMENT, "title": "Curated"}, chat_model="m")
        stage, content = await self.service.get_document_export(data_package_id="pkg", export_format="ttl", chat_model="m")
        self.assertEqual(stage, "curated")
        self.assertIn("Curated", content)

        stage, content = await self.service.get_document_export(
            data_package_id="pkg", export_format="yaml", stage="draft", chat_model="m"
        )
        self.assertEqual((stage, yaml.safe_load(content)), ("draft", DOCUMENT))
        self.assertEqual(
            await self.service.get_document_stages(data_package_id="pkg", chat_model="m"),
            {"draft": True, "grounded": True, "curated": True},
        )

    async def test_requested_stage_must_exist(self):
        state = self._state()
        self.repo.save_extraction_run_state(workflow_id="pkg", state=state, chat_model="m")
        self.service._persist_state_artifacts("pkg", state)

        with self.assertRaises(ExtractionResultNotFoundError):
            await self.service.get_document_export(
                data_package_id="pkg", export_format="ttl", stage="grounded", chat_model="m"
            )
        self.assertEqual(
            await self.service.get_document_stages(data_package_id="pkg", chat_model="m"),
            {"draft": True, "grounded": False, "curated": False},
        )
        self.assertEqual(
            await self.service.get_document_stages(data_package_id="unknown", chat_model="m"),
            {"draft": False, "grounded": False, "curated": False},
        )

    def test_missing_profile_is_reported_as_warning(self):
        self.service._persist_state_artifacts("pkg", self._state(profile_identifier="unknown-profile"))

        warnings = self.repo.load_extraction_warnings("pkg")
        self.assertEqual(len(warnings), 1)
        self.assertIn("Export of draft document failed", warnings[0])

    async def test_document_export_errors(self):
        with self.assertRaises(ExtractionResultNotFoundError):
            await self.service.get_document_export(data_package_id="pkg", export_format="json", chat_model="m")

        state = self._state()
        self.repo.save_extraction_run_state(workflow_id="pkg", state=state, chat_model="m")
        self.service._persist_state_artifacts("pkg", state)
        with patch.object(Graph, "parse", side_effect=ValueError("broken JSON-LD")):
            with self.assertRaises(DocumentExportError):
                await self.service.get_document_export(data_package_id="pkg", export_format="jsonld", chat_model="m")


class FakeExportWorkflowService:
    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[dict] = []

    async def get_document_export(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        stage = "curated" if kwargs["stage"] == "auto" else kwargs["stage"]
        return stage, f"content as {kwargs['export_format']}"

    async def get_document_stages(self, **kwargs):
        self.calls.append(kwargs)
        return {"draft": True, "grounded": True, "curated": False}


class DocumentExportApiTests(unittest.TestCase):
    def test_download_sets_content_type_and_disposition(self):
        expected = {
            "json": ("application/json", "pkg_curated.json"),
            "yaml": ("application/yaml", "pkg_curated.yaml"),
            "jsonld": ("application/ld+json", "pkg_curated.jsonld"),
            "ttl": ("text/turtle", "pkg_curated.ttl"),
            "shacl": ("application/json", "pkg_curated.shacl.json"),
        }
        service = FakeExportWorkflowService()
        client: TestClient = make_test_client(service)  # type: ignore[arg-type]

        for export_format, (media_type, file_name) in expected.items():
            response = client.get(
                "/api/v1/extraction/results/pkg/document",
                params={"format": export_format, "chat_model": "m", "chunking_strategy": "semantic"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], f"{media_type}; charset=utf-8")
            self.assertEqual(response.headers["content-disposition"], f'attachment; filename="{file_name}"')
            self.assertEqual(response.headers["x-document-stage"], "curated")
            self.assertEqual(response.text, f"content as {export_format}")
        self.assertEqual(service.calls[-1], {
            "data_package_id": "pkg",
            "export_format": "shacl",
            "stage": "auto",
            "chunking_strategy": "semantic",
            "chat_model": "m",
        })

    def test_explicit_stage_is_passed_through_and_named_in_file(self):
        service = FakeExportWorkflowService()
        client = make_test_client(service)  # type: ignore[arg-type]

        response = client.get("/api/v1/extraction/results/pkg/document", params={"format": "ttl", "stage": "grounded"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-document-stage"], "grounded")
        self.assertEqual(response.headers["content-disposition"], 'attachment; filename="pkg_grounded.ttl"')
        self.assertEqual(service.calls[-1]["stage"], "grounded")
        self.assertEqual(client.get("/api/v1/extraction/results/pkg/document?stage=final").status_code, 422)

    def test_documents_endpoint_lists_available_stages(self):
        client = make_test_client(FakeExportWorkflowService())  # type: ignore[arg-type]

        response = client.get("/api/v1/extraction/results/pkg/documents", params={"chat_model": "m"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"draft": True, "grounded": True, "curated": False})

    def test_default_format_is_json_and_unknown_format_is_rejected(self):
        client = make_test_client(FakeExportWorkflowService())  # type: ignore[arg-type]

        self.assertEqual(
            client.get("/api/v1/extraction/results/pkg/document").headers["content-type"],
            "application/json; charset=utf-8",
        )
        self.assertEqual(client.get("/api/v1/extraction/results/pkg/document?format=xml").status_code, 422)

    def test_missing_document_and_failed_export_map_to_http_errors(self):
        missing = make_test_client(FakeExportWorkflowService(ExtractionResultNotFoundError("nothing")))  # type: ignore[arg-type]
        failed = make_test_client(FakeExportWorkflowService(DocumentExportError("broken")))  # type: ignore[arg-type]

        self.assertEqual(missing.get("/api/v1/extraction/results/pkg/document").status_code, 404)
        response = failed.get("/api/v1/extraction/results/pkg/document?format=jsonld")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "broken")


if __name__ == "__main__":
    unittest.main()
