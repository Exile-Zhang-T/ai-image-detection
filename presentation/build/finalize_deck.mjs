import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { PresentationFile } from "@oai/artifact-tool";

const SKILL_DIR = "/Users/zhangjintong/.codex/plugins/cache/openai-primary-runtime/presentations/26.1015.12040/skills/presentations";
const workspaceDir = "/Users/zhangjintong/HKUST/ai-image-detection";
const buildDir = path.join(workspaceDir, "presentation/build");
const candidatePath = path.join(buildDir, "deck_candidate.pptx");
const FINAL_PPTX = path.join(workspaceDir, "presentation/out/CV_AI_Image_Detection_Talk_v3.pptx");

const { finalizePresentation } = await import(pathToFileURL(
  path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs"),
).href);

const stagingDir = path.join(buildDir, ".codex-finalizer");
await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(path.dirname(FINAL_PPTX), { recursive: true });

const requirements = {
  explicitTotalSlideCount: 13,
  requiredNativeTableOwnerSlides: [3, 4, 9, 11, 12],
  requiredNativeChartOwnerSlides: [5, 7, 10],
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
    ...[3, 4, 9, 11, 12].flatMap((n) => ["--require-native-table-slide", String(n)]),
  ],
  fontPolicy: { basis: "design", families: ["Arial", "Aptos"] },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir, "CV_AI_Image_Detection_Talk_v3.validation.json"),
});

console.log(JSON.stringify(result, null, 2));
