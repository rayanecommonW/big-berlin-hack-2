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

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0xffffff, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xffffff);

    const camera = new THREE.PerspectiveCamera(34, 1, 0.02, 25);
    camera.position.set(1.06, 0.68, 1.14);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0.06, 0.22, 0.14);
    controls.minDistance = 0.3;
    controls.maxDistance = 5.0;
    controls.maxPolarAngle = Math.PI * 0.49;

    const hemi = new THREE.HemisphereLight(0xffffff, 0xd9d9d9, 1.15);
    scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.55);
    key.position.set(1.6, 2.8, 1.4);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.bias = -0.0005;
    scene.add(key);

    const fill = new THREE.DirectionalLight(0xffffff, 0.55);
    fill.position.set(-1.6, 1.1, -1.2);
    scene.add(fill);

    // Pure white seamless cyclorama floor
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(3.2, 72),
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.96, metalness: 0.0 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(3.2, 32, 0xe5e5e5, 0xf2f2f2);
    grid.position.y = 0.001;
    scene.add(grid);

    const world = new THREE.Group();
    world.rotation.x = -Math.PI / 2;
    scene.add(world);

    // Subtle desk outline (+Y in robot coordinates)
    const deskBorder = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.92, 0.58, 0.012)),
      new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.2 }),
    );
    deskBorder.position.set(0, 0.24, -0.006);
    world.add(deskBorder);

    // Hairline distance arcs behind the table
    for (const [radius, opacity] of [
      [0.65, 0.22],
      [1.25, 0.14],
    ] as const) {
      const arcGeo = new THREE.RingGeometry(radius, radius + 0.003, 64, 1, -Math.PI * 0.9, Math.PI * 0.8);
      const arcMat = new THREE.MeshBasicMaterial({
        color: 0x000000,
        side: THREE.DoubleSide,
        transparent: true,
        opacity,
      });
      const arc = new THREE.Mesh(arcGeo, arcMat);
      arc.position.z = 0.002;
      world.add(arc);
    }

    const trailGeo = new THREE.BufferGeometry();
    const trailMat = new THREE.LineBasicMaterial({ color: 0x777777, transparent: true, opacity: 0.45 });
    const trailLine = new THREE.Line(trailGeo, trailMat);
    world.add(trailLine);
    trailLineRef.current = trailLine;

    const planGeo = new THREE.BufferGeometry();
    const planMat = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.85 });
    const planLine = new THREE.Line(planGeo, planMat);
    world.add(planLine);
    planLineRef.current = planLine;

    const camSightGeo = new THREE.BufferGeometry();
    const camSightMat = new THREE.LineBasicMaterial({ color: 0x999999, transparent: true, opacity: 0.35 });
    const camSightLine = new THREE.Line(camSightGeo, camSightMat);
    camSightLine.visible = false;
    world.add(camSightLine);

    const predVecGeo = new THREE.BufferGeometry();
    const predVecMat = new THREE.LineBasicMaterial({ color: 0x000000 });
    const predVecLine = new THREE.Line(predVecGeo, predVecMat);
    predVecLine.visible = false;
    world.add(predVecLine);

    const predOrb = new THREE.Mesh(
      new THREE.SphereGeometry(0.015, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x000000 }),
    );
    predOrb.visible = false;
    world.add(predOrb);

    // 3D paper cube
    const paperGroup = new THREE.Group();
    paperGroup.visible = false;
    world.add(paperGroup);

    const paperMesh = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.026, 0),
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9, metalness: 0.0, flatShading: true }),
    );
    paperMesh.castShadow = true;
    paperGroup.add(paperMesh);

    paperGroup.add(
      new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(0.027, 0)),
        new THREE.LineBasicMaterial({ color: 0x000000 }),
      ),
    );

    const paperRing = new THREE.Mesh(
      new THREE.RingGeometry(0.04, 0.044, 32),
      new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.DoubleSide, transparent: true, opacity: 0.55 }),
    );
    paperRing.visible = false;
    world.add(paperRing);

    // 3D face target, parabolic throw arc, and 2-POV stereo rays
    const targetGroup = new THREE.Group();
    targetGroup.visible = false;
    world.add(targetGroup);

    const headMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.08, 28, 22),
      new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.45, metalness: 0.08 }),
    );
    headMesh.castShadow = true;
    targetGroup.add(headMesh);

    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const leftEye = new THREE.Mesh(new THREE.SphereGeometry(0.011, 12, 12), eyeMat);
    leftEye.position.set(-0.026, 0.073, 0.014);
    const rightEye = new THREE.Mesh(new THREE.SphereGeometry(0.011, 12, 12), eyeMat);
    rightEye.position.set(0.026, 0.073, 0.014);
    targetGroup.add(leftEye, rightEye);

    const dropGeo = new THREE.BufferGeometry();
    const dropLine = new THREE.Line(
      dropGeo,
      new THREE.LineBasicMaterial({ color: 0x888888, transparent: true, opacity: 0.45 }),
    );
    dropLine.visible = false;
    world.add(dropLine);

    const floorMarker = new THREE.Mesh(
      new THREE.RingGeometry(0.086, 0.094, 36),
      new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.DoubleSide, transparent: true, opacity: 0.45 }),
    );
    floorMarker.visible = false;
    world.add(floorMarker);

    const ballisticGeo = new THREE.BufferGeometry();
    const ballisticLine = new THREE.Line(ballisticGeo, new THREE.LineBasicMaterial({ color: 0x000000 }));
    ballisticLine.visible = false;
    world.add(ballisticLine);

    const povMat = new THREE.MeshBasicMaterial({ color: 0x000000 });
    const pov1Dot = new THREE.Mesh(new THREE.SphereGeometry(0.013, 14, 14), povMat);
    const pov2Dot = new THREE.Mesh(new THREE.SphereGeometry(0.013, 14, 14), povMat);
    pov1Dot.visible = false;
    pov2Dot.visible = false;
    world.add(pov1Dot, pov2Dot);

    const stereoRayGeo = new THREE.BufferGeometry();
    const stereoRays = new THREE.LineSegments(
      stereoRayGeo,
      new THREE.LineBasicMaterial({ color: 0x555555, transparent: true, opacity: 0.45 }),
    );
    stereoRays.visible = false;
    world.add(stereoRays);

    const smoothTargetPos = new THREE.Vector3();
    let hasSmoothTarget = false;

    const manager = new THREE.LoadingManager();
    const stl = new STLLoader(manager);
    const loader = new URDFLoader(manager);

    const matLink = new THREE.MeshStandardMaterial({ color: 0xefefef, roughness: 0.45, metalness: 0.12 });
    const matServo = new THREE.MeshStandardMaterial({ color: 0x161616, roughness: 0.55, metalness: 0.14 });
    const matGripper = new THREE.MeshStandardMaterial({ color: 0x2a2a2a, roughness: 0.48, metalness: 0.16 });
    const matJaw = new THREE.MeshStandardMaterial({ color: 0x0a0a0a, roughness: 0.5, metalness: 0.1 });

    manager.onProgress = (_url, loaded, total) => {
      if (total > 0) setLoadedPct(Math.round((loaded / total) * 100));
    };

    loader.loadMeshCb = (path: string, _mgr: THREE.LoadingManager, done: (mesh: THREE.Object3D, err?: Error) => void) => {
      stl.load(
        path,
        (geo) => {
          geo.computeVertexNormals();
          const fname = path.split('/').pop() ?? '';
          let m = matLink;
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
          if (j.name in robot.joints) robot.setJointValue(j.name, j.q);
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
            if (pts.length > 80) pts.shift();
            trailLineRef.current?.geometry.setFromPoints(pts);
          }
          if (snap.ee.approach) {
            const a = new THREE.Vector3(snap.ee.approach[0], snap.ee.approach[1], snap.ee.approach[2]).normalize();
            camSightGeo.setFromPoints([v, v.clone().addScaledVector(a, 1.25)]);
            camSightLine.visible = true;
          }
        }
      }

      const p3d = snap?.paper_3d;
      const holdingPaper = Boolean(snap?.gripper.holding);
      if (holdingPaper && snap?.ee?.pos) {
        paperGroup.visible = true;
        paperGroup.position.set(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
        paperGroup.rotation.set(nowMs * 0.001, nowMs * 0.0014, 0);
        paperRing.visible = false;
      } else if (p3d?.pos && (!p3d.timestamp || nowSec - p3d.timestamp < 30)) {
        if (p3d.state === 'thrown' && p3d.timestamp && nowSec - p3d.timestamp < 1.3 && snap?.ee?.pos) {
          const frac = Math.min(1, (nowSec - p3d.timestamp) / 1.1);
          const p0 = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
          const dest = hasSmoothTarget ? smoothTargetPos.clone() : new THREE.Vector3(0, -1.3, 0.35);
          const mid = p0.clone().lerp(dest, 0.5);
          mid.z = Math.max(p0.z, dest.z) + 0.45;
          paperGroup.position.copy(new THREE.QuadraticBezierCurve3(p0, mid, dest).getPoint(frac));
          paperGroup.visible = true;
          paperRing.visible = false;
        } else if (p3d.state === 'on_table') {
          paperGroup.visible = true;
          paperGroup.position.set(p3d.pos[0], p3d.pos[1], Math.max(0.026, p3d.pos[2]));
          paperRing.visible = true;
          paperRing.position.set(p3d.pos[0], p3d.pos[1], 0.005);
        } else {
          paperGroup.visible = false;
          paperRing.visible = false;
        }
      } else {
        paperGroup.visible = false;
        paperRing.visible = false;
      }

      const pm = snap?.predicted_move;
      const pmFresh = Boolean(pm?.next_tcp && (!pm.timestamp || nowSec - pm.timestamp < 6.0));
      if (pmFresh && pm && snap?.ee?.pos) {
        const curTcp = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
        const nxtTcp = new THREE.Vector3(pm.next_tcp[0], pm.next_tcp[1], pm.next_tcp[2]);
        predVecGeo.setFromPoints([curTcp, nxtTcp]);
        predVecLine.visible = true;
        predOrb.position.copy(nxtTcp);
        predOrb.visible = true;
      } else {
        predVecLine.visible = false;
        predOrb.visible = false;
      }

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
        targetGroup.rotation.set(0, 0, -Math.atan2(-smoothTargetPos.x, -smoothTargetPos.y));

        dropLine.visible = true;
        dropGeo.setFromPoints([
          new THREE.Vector3(smoothTargetPos.x, smoothTargetPos.y, 0.005),
          smoothTargetPos.clone(),
        ]);
        floorMarker.visible = true;
        floorMarker.position.set(smoothTargetPos.x, smoothTargetPos.y, 0.005);

        if (snap?.ee?.pos) {
          const p0 = new THREE.Vector3(snap.ee.pos[0], snap.ee.pos[1], snap.ee.pos[2]);
          const p2 = smoothTargetPos.clone();
          const mid = p0.clone().lerp(p2, 0.5);
          mid.z = Math.max(p0.z, p2.z) + Math.min(0.55, 0.2 + p0.distanceTo(p2) * 0.18);
          ballisticGeo.setFromPoints(new THREE.QuadraticBezierCurve3(p0, mid, p2).getPoints(28));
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

  const poseLabel = snapshot?.folded_rest
    ? 'Parked'
    : snapshot?.activity && snapshot.activity !== 'idle'
      ? snapshot.activity.replace(/_/g, ' ')
      : 'Ready';

  return (
    <div className="twin-wrap" ref={hostRef}>
      {loadedPct < 100 && !loadErr && <div className="stage-notice">Loading meshes {loadedPct}%</div>}
      {loadErr && <div className="stage-notice">{loadErr}</div>}

      <div className="stage-meta">
        <span>
          <strong>{poseLabel}</strong>
        </span>
        <span>
          Pan {snapshot ? `${snapshot.pan_deg >= 0 ? '+' : ''}${snapshot.pan_deg.toFixed(1)}°` : '--'}
        </span>
        <span>
          Tilt {snapshot ? `${snapshot.tilt_deg >= 0 ? '+' : ''}${snapshot.tilt_deg.toFixed(1)}°` : '--'}
        </span>
        <span>Grip {snapshot ? `${snapshot.gripper.width_mm.toFixed(1)} mm` : '--'}</span>
      </div>
    </div>
  );
}
