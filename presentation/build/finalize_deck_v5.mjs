import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { PresentationFile } from "@oai/artifact-tool";

const SKILL_DIR = "/Users/zhangjintong/.codex/plugins/cache/openai-primary-runtime/presentations/26.1119.11507/skills/presentations";
const workspaceDir = path.resolve(".");
const buildDir = path.join(workspaceDir, "presentation/build");
const candidatePath = path.join(buildDir, "deck_v5_candidate.pptx");
const FINAL_PPTX = path.join(workspaceDir, "presentation/out/CV_AI_Image_Detection_Talk_v5.pptx");

const { finalizePresentation } = await import(pathToFileURL(
  path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs"),
).href);

const stagingDir = path.join(buildDir, ".codex-finalizer-v5");
await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(path.dirname(FINAL_PPTX), { recursive: true });

const tableSlides = [3, 4, 6, 8, 9, 10, 11, 12];
const chartSlides = [7];
const requirements = {
  explicitTotalSlideCount: 13,
  requiredNativeTableOwnerSlides: tableSlides,
  requiredNativeChartOwnerSlides: chartSlides,
  materializeLiteralChartWorkbooks: true,
};

const result = await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath: FINAL_PPTX,
  pythonExecutable: "/Users/zhangjintong/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3",
  integrityValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", "12192000,6858000",
    "--validate-bullet-geometry",
    "--validate-heading-fit",
    ...tableSlides.flatMap((n) => ["--require-native-table-slide", String(n)]),
  ],
  fontPolicy: { basis: "design", families: ["Arial", "Aptos"] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir, "CV_AI_Image_Detection_Talk_v5.validation.json"),
});

console.log(JSON.stringify(result, null, 2));
