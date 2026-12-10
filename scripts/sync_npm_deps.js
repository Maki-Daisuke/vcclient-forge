/**
 * Synchronize locked npm dependencies only when node_modules/.package-lock.json
 * is missing or older than package.json / package-lock.json.
 */
const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const projectRoot = path.resolve(__dirname, "..");

function needsNpmSync(targetDir) {
  const lockPath = path.join(targetDir, "package-lock.json");
  if (!fs.existsSync(lockPath)) {
    throw new Error(`Missing package-lock.json in ${targetDir}`);
  }

  const hiddenLockPath = path.join(targetDir, "node_modules", ".package-lock.json");
  if (!fs.existsSync(hiddenLockPath)) {
    return true;
  }

  const hiddenMtime = fs.statSync(hiddenLockPath).mtimeMs;
  for (const sourceName of ["package.json", "package-lock.json"]) {
    const sourcePath = path.join(targetDir, sourceName);
    if (fs.existsSync(sourcePath) && fs.statSync(sourcePath).mtimeMs > hiddenMtime) {
      return true;
    }
  }

  return false;
}

function main() {
  const targetArg = process.argv[2];
  if (!targetArg) {
    console.error("Usage: node scripts/sync_npm_deps.js <directory>");
    process.exit(1);
  }

  const npmCli = process.env.npm_execpath;
  if (!npmCli) {
    console.error("Run this script through npm.");
    process.exit(1);
  }

  const targetDir = path.resolve(projectRoot, targetArg);
  let shouldSync;
  try {
    shouldSync = needsNpmSync(targetDir);
  } catch (err) {
    console.error(err.message);
    process.exit(1);
  }

  if (!shouldSync) {
    return;
  }

  console.log(`[DEPS] Syncing npm dependencies in ${targetArg}...`);
  const result = spawnSync(process.execPath, [npmCli, "--prefix", targetDir, "ci", "--prefer-offline"], {
    stdio: "inherit",
  });
  if (result.error) {
    console.error(result.error.message);
    process.exit(1);
  }
  if (result.status !== 0) {
    process.exit(result.status ?? 1);
  }
}

if (require.main === module) {
  main();
}

module.exports = { needsNpmSync };
