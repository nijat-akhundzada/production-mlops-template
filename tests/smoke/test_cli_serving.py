import json

from click.testing import CliRunner
from fastapi.testclient import TestClient

from ml_project.cli import cli
from ml_project.serving import create_app
from ml_project.training import train


def test_data_validate_cli(settings, tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps(settings.model_dump(by_alias=True, mode="json")))
    result = CliRunner().invoke(cli, ["data", "validate", "--config", str(config)])
    assert result.exit_code == 0, result.output


def test_serving_contract_uses_shared_schema(settings) -> None:
    trained = train(settings)
    app = create_app(settings, model=trained.model)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/predict", json={"records": [{"number": 4, "category": "new"}]})
    assert response.status_code == 200
    assert set(response.json()) == {"predictions", "model_name", "schema_version"}
