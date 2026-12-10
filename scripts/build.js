const { spawnSync } = require("node:child_process");

const npmCli = process.env.npm_execpath;
if (!npmCli) {
  console.error("Run this script through npm run build.");
  process.exit(1);
}

const tasks = ["build:frontend", "build:desktop", "build:backend"];

for (const task of tasks) {
  const args = task === "build:backend" ? process.argv.slice(2) : [];
  const npmArgs = args.length > 0 ? ["run", task, "--", ...args] : ["run", task];
  const result = spawnSync(process.execPath, [npmCli, ...npmArgs], { stdio: "inherit" });
  if (result.error) {
    console.error(result.error.message);
    process.exit(1);
  }
  if (result.status !== 0) process.exit(result.status ?? 1);
}