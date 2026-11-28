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
    renderer.toneMappingExposure = 1.18;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.02, 25);
    // Framed to show the 7-DoF arm + desk paper (+Y) AND 3D faces behind the table (-Y => +Z in Three.js)
    camera.position.set(1.08, 0.72, 1.15);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.24, 0.22);
    controls.minDistance = 0.28;
    controls.maxDistance = 5.2;
    controls.maxPolarAngle = Math.PI * 0.49;

    // Industrial dark studio lighting (emerald key + cyan rim + warm coral accent)
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x090d16, 0.95);
    scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.85);
    key.position.set(1.4, 2.4, 1.3);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    scene.add(key);

    const rim = new THREE.DirectionalLight(0x06b6d4, 0.95);
    rim.position.set(-1.5, 1.0, -1.2);
    scene.add(rim);

    const accent = new THREE.PointLight(0xf97316, 0.5, 3.2);
    accent.position.set(0.5, 0.45, 0.8);
    scene.add(accent);

    // Architectural dark carbon grid floor covering both desk & behind-table stereo space
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(2.4, 72),
      new THREE.MeshStandardMaterial({ color: 0x0c1018, roughness: 0.88, metalness: 0.12 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(3.6, 36, 0x1e293b, 0x121824);
    grid.position.y = 0.001;
    scene.add(grid);

    // World group converts Z-up robot coordinates (x, y, z) to Y-up Three.js coordinates (x, z, -y)
    const world = new THREE.Group();
    world.rotation.x = -Math.PI / 2;
    scene.add(world);

    // Tabletop deck slab in front of robot base (+Y side in robot frame)
    const deskMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.92, 0.58, 0.014),
      new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.8, metalness: 0.18, transparent: true, opacity: 0.72 }),
    );
    deskMesh.position.set(0, 0.24, -0.008);
    deskMesh.receiveShadow = true;
    world.add(deskMesh);

    const deskBorder = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.92, 0.58, 0.015)),
      new THREE.LineBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.65 }),
    );
    deskBorder.position.copy(deskMesh.position);
    world.add(deskBorder);

    // Behind-table throw sector arcs (-Y hemisphere in robot coords)
    for (const [radius, opacity] of [
      [0.65, 0.45],
      [1.25, 0.3],
      [1.85, 0.18],
    ] as const) {
      const arcGeo = new THREE.RingGeometry(radius, radius + 0.008, 64, 1, -Math.PI * 0.92, Math.PI * 0.84);
      const arcMat = new THREE.MeshBasicMaterial({
        color: 0x10b981,
        side: THREE.DoubleSide,
        transparent: true,
        opacity,
      });
      const arc = new THREE.Mesh(arcGeo, arcMat);
      arc.position.z = 0.003;
      world.add(arc);
    }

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

    // ---------- 1. Live Wrist Camera Sightline Ray ----------
    const camSightGeo = new THREE.BufferGeometry();
    const camSightMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35 });
    const camSightLine = new THREE.Line(camSightGeo, camSightMat);
    camSightLine.visible = false;
    world.add(camSightLine);

    // ---------- 2. Local SLM "Predicted Next Move" Ghost Vector + Target Orb ----------
    const predVecGeo = new THREE.BufferGeometry();
    const predVecMat = new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.9 });
    const predVecLine = new THREE.Line(predVecGeo, predVecMat);
    predVecLine.visible = false;
    world.add(predVecLine);

    const predOrbMat = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.85 });
    const predOrb = new THREE.Mesh(new THREE.SphereGeometry(0.022, 16, 16), predOrbMat);
    predOrb.visible = false;
    world.add(predOrb);

    const predAimGeo = new THREE.BufferGeometry();
    const predAimMat = new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.45 });
    const predAimLine = new THREE.Line(predAimGeo, predAimMat);
    predAimLine.visible = false;
    world.add(predAimLine);

    // ---------- 3. 3D Crumpled Paper Ball (On Desk -> In Gripper Jaws -> Ballistic Flight!) ----------
    const paperGroup = new THREE.Group();
    paperGroup.visible = false;
    world.add(paperGroup);

    const paperMesh = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.028, 0),
      new THREE.MeshStandardMaterial({
        color: 0xf8fafc,
        emissive: 0x38bdf8,
        emissiveIntensity: 0.18,
        roughness: 0.72,
        metalness: 0.05,
        flatShading: true,
      }),
    );
    paperMesh.castShadow = true;
    paperGroup.add(paperMesh);

    const paperCrease = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(0.029, 0)),
      new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.5 }),
    );
    paperGroup.add(paperCrease);

    const paperRing = new THREE.Mesh(
      new THREE.RingGeometry(0.042, 0.054, 32),
      new THREE.MeshBasicMaterial({ color: 0x10b981, side: THREE.DoubleSide, transparent: true, opacity: 0.75 }),
    );
    paperRing.visible = false;
    world.add(paperRing);

    // ---------- 4. 3D Detected Face / Target Avatar + Ballistic Arc + 2-POV Stereo Rays ----------
    const targetGroup = new THREE.Group();
    targetGroup.visible = false;
    world.add(targetGroup);

    const headMat = new THREE.MeshStandardMaterial({
      color: 0x06b6d4,
      emissive: 0x0891b2,
      emissiveIntensity: 0.55,
      roughness: 0.28,
      metalness: 0.2,
      transparent: true,
      opacity: 0.88,
    });
    const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.085, 28, 22), headMat);
    headMesh.castShadow = true;
    targetGroup.add(headMesh);

    const visorMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc, transparent: true, opacity: 0.9 });
    const leftEye = new THREE.Mesh(new THREE.SphereGeometry(0.013, 12, 12), visorMat);
    leftEye.position.set(-0.028, 0.076, 0.016);
    const rightEye = new THREE.Mesh(new THREE.SphereGeometry(0.013, 12, 12), visorMat);
    rightEye.position.set(0.028, 0.076, 0.016);
    targetGroup.add(leftEye, rightEye);

    const haloMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.72,
    });
    const haloRing = new THREE.Mesh(new THREE.RingGeometry(0.115, 0.132, 48), haloMat);
    targetGroup.add(haloRing);

    const dropGeo = new THREE.BufferGeometry();
    const dropMat = new THREE.LineBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: 0.55 });
    const dropLine = new THREE.Line(dropGeo, dropMat);
    dropLine.visible = false;
    world.add(dropLine);

    const floorMarker = new THREE.Mesh(
      new THREE.RingGeometry(0.09, 0.12, 36),
      new THREE.MeshBasicMaterial({ color: 0x10b981, side: THREE.DoubleSide, transparent: true, opacity: 0.65 }),
    );
    floorMarker.visible = false;
    world.add(floorMarker);

    const ballisticGeo = new THREE.BufferGeometry();
    const ballisticMat = new THREE.LineBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.85 });
    const ballisticLine = new THREE.Line(ballisticGeo, ballisticMat);
    ballisticLine.visible = false;
    world.add(ballisticLine);

    const povMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
    const pov1Dot = new THREE.Mesh(new THREE.SphereGeometry(0.018, 14, 14), povMat);
    const pov2Dot = new THREE.Mesh(new THREE.SphereGeometry(0.018, 14, 14), povMat);
    pov1Dot.visible = false;
    pov2Dot.visible = false;
    world.add(pov1Dot, pov2Dot);

    const stereoRayGeo = new THREE.BufferGeometry();
    const stereoRayMat = new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.5 });
    const stereoRays = new THREE.LineSegments(stereoRayGeo, stereoRayMat);
    stereoRays.visible = false;
    world.add(stereoRays);

    const smoothTargetPos = new THREE.Vector3();
    let hasSmoothTarget = false;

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

    renderer.setAnimationLoop((nowMs) => {
      const snap = snapshotRef.current;
      const robot = robotRef.current;
      const nowSec = Date.now() / 1000;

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
          // Live wrist camera sightline vector
          if (snap.ee.approach) {
            const a = new THREE.Vector3(snap.ee.approach[0], snap.ee.approach[1], snap.ee.approach[2]).normalize();
            camSightGeo.setFromPoints([v, v.clone().addScaledVector(a, 1.35)]);
            camSightLine.visible = true;
          }
        }
      }

      // Update 3D Crumpled Paper Ball (on tabletop -> inside gripper -> thrown flight!)
      const p3d = snap?.paper_3d;
      const holdingPaper = Boolean(snap?.gripper.holding);
      if (holdingPaper && snap?.ee?.pos) {
        paperGroup.visible = true;
        paperGroup.position.set(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
        paperGroup.rotation.set(nowMs * 0.001, nowMs * 0.0015, 0);
        paperRing.visible = false;
      } else if (p3d?.pos && (!p3d.timestamp || nowSec - p3d.timestamp < 30)) {
        if (p3d.state === 'thrown' && p3d.timestamp && nowSec - p3d.timestamp < 1.3 && snap?.ee?.pos) {
          const frac = Math.min(1, (nowSec - p3d.timestamp) / 1.1);
          const p0 = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
          const dest = hasSmoothTarget
            ? smoothTargetPos.clone()
            : new THREE.Vector3(0, -1.3, 0.35);
          const mid = p0.clone().lerp(dest, 0.5);
          mid.z = Math.max(p0.z, dest.z) + 0.45;
          const curve = new THREE.QuadraticBezierCurve3(p0, mid, dest);
          paperGroup.position.copy(curve.getPoint(frac));
          paperGroup.rotation.set(nowMs * 0.01, nowMs * 0.015, 0);
          paperGroup.visible = true;
          paperRing.visible = false;
        } else if (p3d.state === 'on_table') {
          paperGroup.visible = true;
          paperGroup.position.set(p3d.pos[0], p3d.pos[1], Math.max(0.026, p3d.pos[2]));
          paperRing.visible = true;
          paperRing.position.set(p3d.pos[0], p3d.pos[1], 0.006);
          const ringScale = 1 + 0.1 * Math.sin(nowMs * 0.006);
          paperRing.scale.set(ringScale, ringScale, 1);
        } else {
          paperGroup.visible = false;
          paperRing.visible = false;
        }
      } else {
        paperGroup.visible = false;
        paperRing.visible = false;
      }

      // Update Local SLM "Predicted Next Move" Ghost Vector + Aim Ray
      const pm = snap?.predicted_move;
      const pmFresh = Boolean(pm?.next_tcp && (!pm.timestamp || nowSec - pm.timestamp < 6.0));
      if (pmFresh && pm && snap?.ee?.pos) {
        const curTcp = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
        const nxtTcp = new THREE.Vector3(pm.next_tcp[0], pm.next_tcp[1], pm.next_tcp[2]);
        const nxtAim = new THREE.Vector3(pm.next_aim_end[0], pm.next_aim_end[1], pm.next_aim_end[2]);
        const col = pm.action === 'throw' ? 0xf97316 : pm.action === 'hold_safety' ? 0xef4444 : 0x34d399;
        predVecMat.color.setHex(col);
        predOrbMat.color.setHex(col);
        predAimMat.color.setHex(col);
        predVecGeo.setFromPoints([curTcp, nxtTcp]);
        predVecLine.visible = true;
        predOrb.position.copy(nxtTcp);
        predOrb.visible = true;
        predAimGeo.setFromPoints([nxtTcp, nxtAim]);
        predAimLine.visible = true;
      } else {
        predVecLine.visible = false;
        predOrb.visible = false;
        predAimLine.visible = false;
      }

      // Update 3D detected face / target avatar, parabolic throw arc, and 2-POV stereo rays
      const t3d = snap?.target_3d;
      const fresh = Boolean(t3d?.pos && (!t3d.timestamp || nowSec - t3d.timestamp < 20));
      if (fresh && t3d?.pos) {
        const rawTarget = new THREE.Vector3(t3d.pos[0], t3d.pos[1], Math.max(0.12, t3d.pos[2]));
        if (!hasSmoothTarget) {
          smoothTargetPos.copy(rawTarget);
          hasSmoothTarget = true;
        } else {
          smoothTargetPos.lerp(rawTarget, 0.22);
        }

        targetGroup.visible = true;
        targetGroup.position.copy(smoothTargetPos);
        const yawToBase = Math.atan2(-smoothTargetPos.x, -smoothTargetPos.y);
        targetGroup.rotation.set(0, 0, -yawToBase);

        const pulse = 1 + 0.08 * Math.sin(nowMs * 0.005);
        haloRing.scale.set(pulse, pulse, 1);
        haloRing.rotation.x = Math.PI * 0.5;
        const isStereo = t3d.method === 'stereo_2pov';
        const isBin = t3d.target_type === 'bin';
        const colHex = isBin ? 0xf97316 : isStereo ? 0x10b981 : 0x06b6d4;
        headMat.color.setHex(colHex);
        headMat.emissive.setHex(colHex);
        haloMat.color.setHex(colHex);

        dropLine.visible = true;
        dropGeo.setFromPoints([
          new THREE.Vector3(smoothTargetPos.x, smoothTargetPos.y, 0.006),
          smoothTargetPos.clone(),
        ]);
        floorMarker.visible = true;
        floorMarker.position.set(smoothTargetPos.x, smoothTargetPos.y, 0.006);

        if (snap?.ee?.pos) {
          const p0 = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
          const p2 = smoothTargetPos.clone();
          const mid = p0.clone().lerp(p2, 0.5);
          mid.z = Math.max(p0.z, p2.z) + Math.min(0.55, 0.2 + p0.distanceTo(p2) * 0.18);
          const curve = new THREE.QuadraticBezierCurve3(p0, mid, p2);
          ballisticGeo.setFromPoints(curve.getPoints(28));
          ballisticLine.visible = true;
        } else {
          ballisticLine.visible = false;
        }

        if (t3d.pov1_cam && t3d.pov2_cam) {
          const c1 = new THREE.Vector3(t3d.pov1_cam[0], t3d.pov1_cam[1], t3d.pov1_cam[2]);
          const c2 = new THREE.Vector3(t3d.pov2_cam[0], t3d.pov2_cam[1], t3d.pov2_cam[2]);
          pov1Dot.position.copy(c1);
          pov2Dot.position.copy(c2);
          pov1Dot.visible = true;
          pov2Dot.visible = true;
          stereoRayGeo.setFromPoints([c1, smoothTargetPos.clone(), c2, smoothTargetPos.clone()]);
          stereoRays.visible = true;
        } else {
          pov1Dot.visible = false;
          pov2Dot.visible = false;
          stereoRays.visible = false;
        }
      } else {
        targetGroup.visible = false;
        dropLine.visible = false;
        floorMarker.visible = false;
        ballisticLine.visible = false;
        pov1Dot.visible = false;
        pov2Dot.visible = false;
        stereoRays.visible = false;
        hasSmoothTarget = false;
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

  const t3d = snapshot?.target_3d;
  const p3d = snapshot?.paper_3d;
  const pm = snapshot?.predicted_move;

  return (
    <div className="twin-wrap" ref={hostRef}>
      <div className="twin-overlay-top">
        <div className="twin-badge">
          7-DoF TWIN &bull; {snapshot?.mode === 'real' ? 'HARDWARE SYNC' : 'SIMULATION'} &bull;{' '}
          {snapshot?.folded_rest ? 'REST PARKED' : snapshot?.facing_rear ? 'REAR (-Y)' : 'FRONT (+Y)'}
        </div>
        <div className="twin-badge">
          TCP:{' '}
          {snapshot?.ee
            ? `${(snapshot.ee.pos[0] * 100).toFixed(1)}, ${(snapshot.ee.pos[1] * 100).toFixed(1)}, ${(snapshot.ee.pos[2] * 100).toFixed(1)} cm`
            : '—'}
        </div>
      </div>

      {(t3d?.pos || p3d?.pos || pm) && (
        <div className="twin-overlay-top" style={{ top: 42, flexWrap: 'wrap', gap: 6 }}>
          {t3d?.pos && (
            <div
              className="twin-badge"
              style={{
                borderColor: t3d.method === 'stereo_2pov' ? 'rgba(16,185,129,0.55)' : 'rgba(6,182,212,0.45)',
                color: t3d.method === 'stereo_2pov' ? 'var(--accent-mint)' : 'var(--accent-cyan)',
              }}
            >
              3D {(t3d.target_type ?? 'face').toUpperCase()}: [{t3d.pos[0].toFixed(2)}, {t3d.pos[1].toFixed(2)},{' '}
              {t3d.pos[2].toFixed(2)}m]
              {t3d.depth_m != null ? ` • ${t3d.depth_m.toFixed(2)}m` : ''}
              {t3d.method ? ` • ${t3d.method.toUpperCase()}` : ''}
            </div>
          )}
          {p3d?.pos && (
            <div
              className="twin-badge"
              style={{ borderColor: 'rgba(248,250,252,0.35)', color: '#f8fafc' }}
            >
              3D PAPER: {p3d.state.toUpperCase().replace('_', ' ')} [{(p3d.pos[0] * 100).toFixed(0)},{' '}
              {(p3d.pos[1] * 100).toFixed(0)}cm]
            </div>
          )}
          {pm && (
            <div
              className="twin-badge"
              style={{ borderColor: 'rgba(16,185,129,0.5)', color: 'var(--accent-mint)' }}
            >
              SLM NEXT: {pm.action.toUpperCase()} ({pm.pan_delta_deg >= 0 ? '+' : ''}
              {pm.pan_delta_deg}°, {pm.tilt_delta_deg >= 0 ? '+' : ''}
              {pm.tilt_delta_deg}°) &bull; {pm.latency_ms}ms
            </div>
          )}
        </div>
      )}

      <div className="twin-overlay-bottom">
        <div className="twin-badge">
          PAN {snapshot ? `${snapshot.pan_deg >= 0 ? '+' : ''}${snapshot.pan_deg.toFixed(1)}°` : '—'} &bull; TILT{' '}
          {snapshot ? `${snapshot.tilt_deg >= 0 ? '+' : ''}${snapshot.tilt_deg.toFixed(1)}°` : '—'}
        </div>
        {loadedPct < 100 && !loadErr && <div className="twin-badge">Loading URDF meshes {loadedPct}%...</div>}
        {loadErr && (
          <div className="twin-badge" style={{ color: '#ef4444' }}>
            {loadErr}
          </div>
        )}
      </div>
    </div>
  );
}
