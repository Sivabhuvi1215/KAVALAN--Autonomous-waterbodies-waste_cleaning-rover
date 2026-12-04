// hooks/useVisionAI.ts
import { useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgl';
import '@tensorflow/tfjs-backend-cpu';
import * as cocossd from '@tensorflow-models/coco-ssd';

export type VisionClassification = 'TARGET' | 'OBSTACLE';

export interface VisionDetection {
  classification: VisionClassification;
  className: string;
  confidence: number;
  bbox: [number, number, number, number];
  forwardM: number | null;
  lateralM: number | null;
}

export interface CameraCalibration {
  cameraHeightM: number;
  pitchDeg: number;
  focalXpx: number;
  focalYpx: number;
}

export type VisionModelStatus = 'LOADING' | 'READY' | 'ERROR';

export interface VisionDecision {
  detectedClass: 'TARGET' | 'OBSTACLE' | 'CLEAR';
  confidence: number;
  xNorm: number;
  isModelReady: boolean;
  modelStatus: VisionModelStatus;
  visionError: string | null;
  frameWidth: number;
  frameHeight: number;
  focusBBox: VisionDetection['bbox'] | null;
  forwardM: number | null;
  lateralM: number | null;
  detections: VisionDetection[];
}

const KNOWN_TRASH = [
  'bottle',
  'cup',
  'fork',
  'knife',
  'spoon',
  'bowl',
  'apple',
  'banana',
  'mouse',
  'cell phone',
  'sports ball',
  'scissors',
  'toothbrush',
];

const KNOWN_OBSTACLES = [
  'person',
  'chair',
  'couch',
  'potted plant',
  'laptop',
  'tv',
  'monitor',
  'keyboard',
  'book',
  'vase',
  'backpack',
  'suitcase',
];

const DETECTION_DIAGNOSTIC_INTERVAL_MS = 3000;
const FRAME_WARNING_INTERVAL_MS = 5000;
const RAD_PER_DEG = Math.PI / 180;

function projectToGround(
  bbox: VisionDetection['bbox'],
  frameWidth: number,
  frameHeight: number,
  calibration: CameraCalibration | null,
): { forwardM: number; lateralM: number } | null {
  if (!calibration) return null;

  const [x, y, width, height] = bbox;
  const contactX = x + width / 2;
  const contactY = y + height;
  const rayAngle =
    calibration.pitchDeg * RAD_PER_DEG +
    Math.atan2(contactY - frameHeight / 2, calibration.focalYpx);
  const tangent = Math.tan(rayAngle);
  if (!Number.isFinite(tangent) || tangent <= 0) return null;

  const forwardM = calibration.cameraHeightM / tangent;
  const lateralM = forwardM * ((contactX - frameWidth / 2) / calibration.focalXpx);
  if (!Number.isFinite(forwardM) || !Number.isFinite(lateralM) || forwardM <= 0) return null;
  return { forwardM, lateralM };
}

export function useVisionAI(
  elementId: string,
  enabled: boolean,
  calibration: CameraCalibration | null = null,
): VisionDecision {
  const [modelReady, setModelReady] = useState(false);
  const [decision, setDecision] = useState<VisionDecision>({
    detectedClass: 'CLEAR',
    confidence: 0,
    xNorm: 0,
    isModelReady: false,
    modelStatus: 'LOADING',
    visionError: null,
    frameWidth: 0,
    frameHeight: 0,
    focusBBox: null,
    forwardM: null,
    lateralM: null,
    detections: [],
  });

  const modelRef = useRef<cocossd.ObjectDetection | null>(null);
  const frameId = useRef<number | null>(null);

  useEffect(() => {
    let active = true;
    async function loadModel() {
      console.log('[VISION] Initializing TensorFlow...');
      try {
        const webglAvailable = await tf.setBackend('webgl');
        if (!webglAvailable) throw new Error('TensorFlow.js could not activate the WebGL backend.');
        await tf.ready();
        console.log('[VISION] TF Backend set to:', tf.getBackend());
      } catch (webglError) {
        console.warn('[VISION] WebGL backend initialization failed; falling back to CPU.', webglError);
        const cpuAvailable = await tf.setBackend('cpu');
        if (!cpuAvailable) throw new Error('TensorFlow.js could not activate either WebGL or CPU.');
        await tf.ready();
        console.log('[VISION] TF Backend fallback set to:', tf.getBackend());
      }

      if (!active) return;
      console.log('[VISION] Downloading COCO-SSD Model...');
      const model = await cocossd.load();
      if (!active) {
        model.dispose();
        return;
      }
      console.log('[VISION] Model Loaded Successfully!');
      modelRef.current = model;
      setModelReady(true);
      setDecision((current) => ({ ...current, modelStatus: 'READY', visionError: null }));
    }
    void loadModel().catch((error: unknown) => {
      console.error('[VISION] Model initialization failed.', error);
      setDecision((current) => ({
        ...current,
        modelStatus: 'ERROR',
        visionError: error instanceof Error ? error.message : String(error),
      }));
    });
    return () => {
      active = false;
      modelRef.current?.dispose();
      modelRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!enabled || !modelReady || !modelRef.current) {
      setDecision((current) =>
        current.detectedClass === 'CLEAR' &&
        current.confidence === 0 &&
        current.frameWidth === 0 &&
        current.frameHeight === 0 &&
        current.detections.length === 0
          ? current
          : {
              ...current,
              detectedClass: 'CLEAR',
              confidence: 0,
              xNorm: 0,
              visionError: null,
              frameWidth: 0,
              frameHeight: 0,
              focusBBox: null,
              forwardM: null,
              lateralM: null,
              detections: [],
            },
      );
      return;
    }

    let active = true;
    let detectionErrorReported = false;
    let lastDiagnosticLogAt = 0;
    let lastFrameWarningAt = 0;
    const detect = async () => {
      try {
        const el = document.getElementById(elementId);
        if (!(el instanceof HTMLVideoElement) && !(el instanceof HTMLImageElement)) {
          const now = performance.now();
          if (now - lastFrameWarningAt >= FRAME_WARNING_INTERVAL_MS) {
            lastFrameWarningAt = now;
            console.warn(`[VISION] Camera element "${elementId}" is missing or is not a video/image element.`, el);
          }
          return;
        }

        const frameWidth = el instanceof HTMLVideoElement ? el.videoWidth : el.naturalWidth;
        const frameHeight = el instanceof HTMLVideoElement ? el.videoHeight : el.naturalHeight;
        if (el && frameWidth && frameHeight) {
          const model = modelRef.current;
          if (!model) return;
          const predictions = await model.detect(el);
          if (!active) return;
          const detections: VisionDetection[] = predictions.flatMap((prediction) => {
            const [x, y, width, height] = prediction.bbox;
            const area = width * height;
            const isTooTall = height > frameHeight * 0.5;
            const isTooLarge = area > frameWidth * frameHeight * 0.35;
            const isHighUp = y < frameHeight * 0.4;
            let classification: VisionClassification | null = null;

            if (
              KNOWN_OBSTACLES.includes(prediction.class) ||
              isTooTall ||
              isTooLarge ||
              isHighUp
            ) {
              classification = 'OBSTACLE';
            } else if (KNOWN_TRASH.includes(prediction.class) && !isHighUp) {
              classification = 'TARGET';
            }

            if (!classification) return [];
            const bbox: VisionDetection['bbox'] = [x, y, width, height];
            const groundPosition = projectToGround(bbox, frameWidth, frameHeight, calibration);
            return [{
              classification,
              className: prediction.class,
              confidence: prediction.score,
              bbox,
              forwardM: groundPosition?.forwardM ?? null,
              lateralM: groundPosition?.lateralM ?? null,
            }];
          });

          const obstacles = detections.filter((detection) => detection.classification === 'OBSTACLE');
          const targets = detections.filter((detection) => detection.classification === 'TARGET');
          const focus = obstacles.length
            ? obstacles.reduce((largest, detection) =>
                detection.bbox[2] * detection.bbox[3] > largest.bbox[2] * largest.bbox[3]
                  ? detection
                  : largest,
              )
            : targets.reduce<VisionDetection | null>(
                (mostConfident, detection) =>
                  !mostConfident ||
                  (detection.forwardM !== null &&
                    (mostConfident.forwardM === null || detection.forwardM < mostConfident.forwardM)) ||
                  (detection.forwardM === mostConfident.forwardM &&
                    detection.confidence > mostConfident.confidence)
                    ? detection
                    : mostConfident,
                null,
              );

          const now = performance.now();
          if (now - lastDiagnosticLogAt >= DETECTION_DIAGNOSTIC_INTERVAL_MS) {
            lastDiagnosticLogAt = now;
            console.groupCollapsed(
              `[VISION] Frame analyzed (${frameWidth}x${frameHeight}) · ${predictions.length} COCO-SSD prediction(s)`,
            );
            console.log('Backend:', tf.getBackend());
            console.log('Camera source:', el.currentSrc || el.src || '(source unavailable)');
            console.log('Raw model predictions:', predictions);
            console.log('Classified detections:', detections);
            console.log('Selected focus:', focus ?? 'CLEAR');
            console.groupEnd();
          }

          const centerX = focus ? focus.bbox[0] + focus.bbox[2] / 2 : frameWidth / 2;
          setDecision({
            detectedClass: focus?.classification ?? 'CLEAR',
            confidence: focus?.confidence ?? 0,
            xNorm: focus ? (centerX - frameWidth / 2) / (frameWidth / 2) : 0,
            isModelReady: true,
            frameWidth,
            frameHeight,
            focusBBox: focus?.bbox ?? null,
            forwardM: focus?.forwardM ?? null,
            lateralM: focus?.lateralM ?? null,
            modelStatus: 'READY',
            visionError: null,
            detections,
          });
          detectionErrorReported = false;
          lastFrameWarningAt = 0;
        } else {
          const now = performance.now();
          if (now - lastFrameWarningAt >= FRAME_WARNING_INTERVAL_MS) {
            lastFrameWarningAt = now;
            console.warn('[VISION] Camera element is present but has no decoded frame yet.', {
              source: el.currentSrc || el.src || '(source unavailable)',
              frameWidth,
              frameHeight,
              readyState: el instanceof HTMLVideoElement ? el.readyState : undefined,
              complete: el instanceof HTMLImageElement ? el.complete : undefined,
            });
          }
          setDecision((current) =>
            current.detectedClass === 'CLEAR' &&
            current.detections.length === 0 &&
            current.frameWidth === 0 &&
            current.frameHeight === 0
              ? current
              : {
                  ...current,
                  detectedClass: 'CLEAR',
                  confidence: 0,
                  xNorm: 0,
                  frameWidth: 0,
                  frameHeight: 0,
                  focusBBox: null,
                  forwardM: null,
                  lateralM: null,
                  detections: [],
                },
          );
        }
      } catch (error) {
        if (!active) return;
        const visionError = error instanceof Error ? error.message : String(error);
        if (!detectionErrorReported) {
          console.error('[VISION] Failed to process a camera frame.', {
            error: visionError,
            elementId,
            backend: tf.getBackend(),
          });
          detectionErrorReported = true;
        }
        setDecision((current) => ({
          ...current,
          detectedClass: 'CLEAR',
          confidence: 0,
          xNorm: 0,
          visionError,
          frameWidth: 0,
          frameHeight: 0,
          focusBBox: null,
          forwardM: null,
          lateralM: null,
          detections: [],
        }));
      } finally {
        if (active) frameId.current = requestAnimationFrame(detect);
      }
    };

    detect();
    return () => {
      active = false;
      if (frameId.current) cancelAnimationFrame(frameId.current);
    };
  }, [enabled, modelReady, elementId, calibration]);

  return { ...decision, isModelReady: modelReady };
}