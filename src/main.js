import { Logger } from "./utils/logger.js";
import { AcousticsRKDG } from "./simulation/acoustics_rkdg.js";
import { FVScalarRender } from "./render/render.js";

/**
 * Find and set up WebGPU in the user's browser, if available.
 * @returns The device, context, canvas, and presentationFormat.
 */
async function initWebGPU() {
    Logger.info("Requesting WebGPU adapter...");

    // Check if the browser suppors WebGPU
    if (!navigator.gpu) {
        Logger.error("WebGPU is not supported in this browser.");
        return null;
    }

    // Request a GPU adapter
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
        Logger.error("Failed to find a compatible WebGPU adapter.");
        return null;
    }

    // Request a logical device
    const device = await adapter.requestDevice();
    device.lost.then((info) => Logger.error(`WebGPU device lost: ${info.message}`));
    Logger.info("WebGPU Device initialized successfully.")

    // Configure the canvas
    const canvas = document.getElementById("sim-canvas");
    canvas.width = 512; // Drawing buffer size; CSS only sets the display size
    canvas.height = 512;
    const context = canvas.getContext("webgpu");

    // Get the optimal texture format for the display
    const presentationFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
        device: device,
        format: presentationFormat,
        alphaMode: "premultiplied",
    });
    Logger.info(`Canvas configured with format: ${presentationFormat}`);

    return {device, context, canvas, presentationFormat};
}

/**
 * Start the simulator.
 */
async function main() {
  Logger.info("Welcome to FVM Sandbox, version 0.1!");

  // Configure UI Elements
  const btnPlay = document.getElementById("btn-play");
  const btnStep = document.getElementById("btn-step");
  const btnReset = document.getElementById("btn-reset");

  // Initialize WebGPU
  const gpu = await initWebGPU();
  if (!gpu) {
    Logger.error("WebGPU not found.");
    return;
  }

  // Initialize the linear acoustics solver (periodic unit square)
  //   rho_t + div u = 0,  u_t + grad(rho) / c^2 = 0
  const NX = 128;
  const NY = 128;
  const SOUND_SPEED = 1.0;
  const STEPS_PER_FRAME = 10; // RK3 steps per animation frame / Step click
  const sim = await AcousticsRKDG.create(gpu.device, {
    nx: NX, ny: NY, c: SOUND_SPEED,
  });
  Logger.info(`Solver initialized: ${NX}x${NY} cells, dt = ${sim.dt.toExponential(3)}.`);

  // Initial condition: Gaussian pressure pulse at the center, fluid at rest
  const initialCondition = (x, y) => [
    Math.exp(-200 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)), // rho
    0, // u
    0, // v
  ];
  sim.setInitial(initialCondition);
  Logger.info("Gaussian pulse initialized.");

  // Rendering logic
  const renderer = new FVScalarRender();
  await renderer.init(gpu.device, gpu.presentationFormat);
  const drawOpts = { nx: NX, ny: NY, variable: 0, minValue: -0.5, maxValue: 0.5 };

  /**
   * Advance the solver by nSteps RK3 steps (possibly zero) and draw the result.
   */
  function advanceAndRender(nSteps) {
    const commandEncoder = gpu.device.createCommandEncoder();
    if (nSteps > 0) sim.encodeSteps(commandEncoder, nSteps);
    renderer.draw(commandEncoder, gpu.context, sim.Q, drawOpts);
    gpu.device.queue.submit([commandEncoder.finish()]);
  }
  advanceAndRender(0);
  Logger.info("Rendered frame.");

  // Animation loop
  let playing = false;
  function loop() {
    if (!playing) return;
    advanceAndRender(STEPS_PER_FRAME);
    requestAnimationFrame(loop);
  }

  // UI event listeners
  btnPlay.addEventListener("click", () => {
    playing = !playing;
    Logger.info(playing ? "Playing." : "Paused.");
    if (playing) requestAnimationFrame(loop);
  });
  btnStep.addEventListener("click", () => {
    advanceAndRender(STEPS_PER_FRAME);
    Logger.info(`Advanced ${STEPS_PER_FRAME} steps, t = ${sim.time.toFixed(4)}.`);
  });
  btnReset.addEventListener("click", () => {
    sim.setInitial(initialCondition);
    advanceAndRender(0);
    Logger.info("Reset to initial condition.");
  });
}

main();
