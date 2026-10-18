import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const finalPath = "/Users/zhangjintong/HKUST/ai-image-detection/presentation/out/CV_AI_Image_Detection_Talk_v2.pptx";
const outDir = "/Users/zhangjintong/HKUST/ai-image-detection/presentation/build/final_renders";
await fs.mkdir(outDir, { recursive: true });

const deck = await PresentationFile.importPptx(await FileBlob.load(finalPath));
for (const [index, slide] of deck.slides.items.entries()) {
  const stem = `slide-${String(index + 1).padStart(2, "0")}`;
  const png = await deck.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(outDir, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
}
console.log("slides:", deck.slides.items.length);
