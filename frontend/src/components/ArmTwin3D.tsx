import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import URDFLoader, { type URDFJoint, type URDFRobot } from 'urdf-loader';
import type { RobotSnapshot } from '../types';

interface Props {
  snapshot: RobotSnapshot | null;
  urdfUrl: string;
  planPath: number[][];
}

const GRIPPER_JOINT = 'rev_motor_08';

export function ArmTwin3D({ snapshot, urdfUrl, planPath }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const robotRef = useRef<URDFRobot | null>(null);
  const trailPtsRef = useRef<THREE.Vector3[]>([]);
  const trailLineRef = useRef<THREE.Line | null>(null);
  const planLineRef = useRef<THREE.Line | null>(null);
  const snapshotRef = useRef<RobotSnapshot | null>(snapshot);
  snapshotRef.current = snapshot;
  const [loadedPct, setLoadedPct] = useState(0);
  const [loadErr, setLoadErr] = useState<string | null>(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, 1, 0.02, 20);
    camera.position.set(0.62, 0.48, 0.62);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.19, -0.14);
    controls.minDistance = 0.25;
    controls.maxDistance = 2.6;
    controls.maxPolarAngle = Math.PI * 0.49;

    // Industrial dark studio lighting (emerald key + cyan rim + warm coral accent)
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x090d16, 0.9);
    scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.8);
    key.position.set(1.2, 2.0, 1.1);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    scene.add(key);

    const rim = new THREE.DirectionalLight(0x06b6d4, 0.9);
    rim.position.set(-1.3, 0.9, -1.0);
    scene.add(rim);

    const accent = new THREE.PointLight(0xf97316, 0.45, 2.5);
    accent.position.set(0.4, 0.35, -0.5);
    scene.add(accent);

    // Architectural dark carbon grid floor (completely distinct visual identity)
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(0.95, 64),
      new THREE.MeshStandardMaterial({ color: 0x0c1018, roughness: 0.88, metalness: 0.12 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(1.4, 28, 0x1e293b, 0x131a26);
    grid.position.y = 0.001;
    scene.add(grid);

    // Outward throw sector arc (polar guide on the floor facing +Y in robot frame => -Z in Three.js)
    const ringGeo = new THREE.RingGeometry(0.36, 0.366, 64, 1, Math.PI * 0.08, Math.PI * 0.84);
    const ringMat = new THREE.MeshBasicMaterial({ color: 0x10b981, side: THREE.DoubleSide, transparent: true, opacity: 0.45 });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.002;
    scene.add(ring);

    // World group converts Z-up robot coordinates to Y-up Three.js coordinates
    const world = new THREE.Group();
    world.rotation.x = -Math.PI / 2;
    scene.add(world);

    // End-effector trail & planned trajectory lines
    const trailGeo = new THREE.BufferGeometry();
    const trailMat = new THREE.LineBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: 0.75 });
    const trailLine = new THREE.Line(trailGeo, trailMat);
    world.add(trailLine);
    trailLineRef.current = trailLine;

    const planGeo = new THREE.BufferGeometry();
    const planMat = new THREE.LineBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.9 });
    const planLine = new THREE.Line(planGeo, planMat);
    world.add(planLine);
    planLineRef.current = planLine;

    // Load 7-DoF arm URDF with brushed titanium + carbon + emerald-coral gripper finish
    const manager = new THREE.LoadingManager();
    const stl = new STLLoader(manager);
    const loader = new URDFLoader(manager);

    const matTitanium = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.34, metalness: 0.55 });
    const matServo = new THREE.MeshStandardMaterial({ color: 0x171c26, roughness: 0.45, metalness: 0.25 });
    const matGripper = new THREE.MeshStandardMaterial({ color: 0x10b981, roughness: 0.36, metalness: 0.28 });
    const matJaw = new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.42, metalness: 0.15 });

    manager.onProgress = (_url, loaded, total) => {
      if (total > 0) setLoadedPct(Math.round((loaded / total) * 100));
    };

    loader.loadMeshCb = (path: string, _mgr: THREE.LoadingManager, done: (mesh: THREE.Object3D, err?: Error) => void) => {
      stl.load(
        path,
        (geo) => {
          geo.computeVertexNormals();
          const fname = path.split('/').pop() ?? '';
          let m = matTitanium;
          if (/ST3215/i.test(fname)) m = matServo;
          else if (/Gripper_Jaw/i.test(fname)) m = matJaw;
          else if (/Gripper_Base|Gripper_Gear/i.test(fname)) m = matGripper;
          const mesh = new THREE.Mesh(geo, m);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          done(mesh);
        },
        undefined,
        (err) => done(null as unknown as THREE.Object3D, err instanceof Error ? err : new Error(String(err))),
      );
    };

    let disposed = false;
    loader.load(
      urdfUrl,
      (robot) => {
        if (disposed) return;
        world.add(robot);
        robotRef.current = robot;
        setLoadedPct(100);
      },
      undefined,
      (err) => {
        if (!disposed) setLoadErr(err instanceof Error ? err.message : 'Failed to load URDF');
      },
    );

    const resize = () => {
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    resize();

    renderer.setAnimationLoop(() => {
      const snap = snapshotRef.current;
      const robot = robotRef.current;
      if (snap && robot) {
        for (const j of snap.joints) {
          if (j.name === GRIPPER_JOINT) continue;
          if (j.name in robot.joints) {
            robot.setJointValue(j.name, j.q);
          }
        }
        const gear = robot.joints[GRIPPER_JOINT] as URDFJoint | undefined;
        if (gear) {
          const closed = 1 - Math.max(0, Math.min(1, snap.gripper.open));
          const upper = Number(gear.limit?.upper ?? 2.2);
          robot.setJointValue(GRIPPER_JOINT, closed * upper);
        }
        if (snap.ee?.pos) {
          const v = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
          const pts = trailPtsRef.current;
          if (pts.length === 0 || pts[pts.length - 1].distanceTo(v) > 0.004) {
            pts.push(v);
            if (pts.length > 90) pts.shift();
            trailLineRef.current?.geometry.setFromPoints(pts);
          }
        }
      }
      controls.update();
      renderer.render(scene, camera);
    });

    return () => {
      disposed = true;
      renderer.setAnimationLoop(null);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      robotRef.current = null;
    };
  }, [urdfUrl]);

  useEffect(() => {
    const line = planLineRef.current;
    if (!line) return;
    if (!planPath.length) {
      line.geometry.setFromPoints([]);
      return;
    }
    line.geometry.setFromPoints(planPath.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
  }, [planPath]);

  return (
    <div className="twin-wrap" ref={hostRef}>
      <div className="twin-overlay-top">
        <div className="twin-badge">
          7-DoF DIGITAL TWIN &bull; {snapshot?.mode === 'real' ? 'HARDWARE SYNC' : 'SIMULATION'}
        </div>
        <div className="twin-badge">
          TCP:{' '}
          {snapshot?.ee
            ? `${(snapshot.ee.pos[0] * 100).toFixed(1)}, ${(snapshot.ee.pos[1] * 100).toFixed(1)}, ${(snapshot.ee.pos[2] * 100).toFixed(1)} cm`
            : '—'}
        </div>
      </div>
      <div className="twin-overlay-bottom">
        <div className="twin-badge">
          PAN {snapshot ? `${snapshot.pan_deg >= 0 ? '+' : ''}${snapshot.pan_deg.toFixed(1)}°` : '—'} &bull; TILT{' '}
          {snapshot ? `${snapshot.tilt_deg >= 0 ? '+' : ''}${snapshot.tilt_deg.toFixed(1)}°` : '—'}
        </div>
        {loadedPct < 100 && !loadErr && <div className="twin-badge">Loading URDF meshes {loadedPct}%...</div>}
        {loadErr && <div className="twin-badge" style={{ color: '#ef4444' }}>{loadErr}</div>}
      </div>
    </div>
  );
}
