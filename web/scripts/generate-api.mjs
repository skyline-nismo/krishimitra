import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import openapiTS, { astToString } from "openapi-typescript";

const schema = execFileSync(
  "uv",
  ["run", "--locked", "python", "-c", "import json; from krishimitra.app import app; print(json.dumps(app.openapi()))"],
  { cwd: new URL("../../", import.meta.url), encoding: "utf8" },
);

const types = await openapiTS(JSON.parse(schema));
writeFileSync(new URL("../src/api-types.ts", import.meta.url), astToString(types));
