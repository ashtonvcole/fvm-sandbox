import { Logger } from "./utils/logger.js";
import { ComputationalGrid } from "./core/grid.js";
import { initializeDroplet } from "./systems/swe/system.js";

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
    Logger.info("WebGPU Device initialized successfully.")

    // Configure the canvas
    const canvas = document.getElementById("sim-canvas");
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

  // Initialize simulation grid
  const DISPLAY_WIDTH = 128;
  const DISPLAY_HEIGHT = 128;
  const NUM_GHOST_CELLS = 1;
  const grid = new ComputationalGrid(
    gpu.device,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT,
    NUM_GHOST_CELLS,
    1,
    2,
    "rgba32float"
  );
  Logger.info(`Grid initialized with ${grid.totalWidth}x${grid.totalHeight} cells, including ghost cells.`);

  // Initialize simulation data
  const RADIUS = 5;
  const DH = 1;
  const initialData = initializeDroplet(
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT,
    NUM_GHOST_CELLS,
    RADIUS,
    DH
  );
  Logger.info("Droplet case initialized.");

  // Send data to WebGPU
  try {
    grid.writeInitialData(gpu.device, initialData);
    Logger.info("Successfully uploaded inital conditions to WebGPU.")
  } catch (e) {
    Logger.error(`Failed to upload data: ${e.message}`);
  }

  // Rendering logic
  const renderer = new Renderer(gpu.device, gpu.presentationFormat);
  function renderFrame() {
    const commandEncoder = gpu.device.createCommandEncoder();
    renderer.draw(commandEncoder, gpu.context, grid.state.readTextures);
    gpu.device.queue.submit([commandEncoder.finish()]);
  }
  renderFrame();
  Logger.info("Rendered frame.");

  // Mock UI event listeners
  btnPlay.addEventListener("click", () => {
    Logger.info("Play/pause button clicked");
  });
  btnStep.addEventListener("click", () => {
    Logger.info("Step button clicked");
    grid.state.swap();
    Logger.info("Swapped ping-pong state.");
    renderFrame();
    Logger.info("Rendered frame.");
  });
  btnReset.addEventListener("click", () => {
    Logger.info("Reset button clicked");
    grid.writeInitialData(gpu.device, initialData);
    Logger.info("Reset memory to initial state.");
    renderFrame();
    Logger.info("Rendered frame.");
  });
}

main();
