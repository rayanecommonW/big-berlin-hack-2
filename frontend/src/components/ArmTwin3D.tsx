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
    renderer.setClearColor(0xfafafa, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xfafafa);

    const camera = new THREE.PerspectiveCamera(35, 1, 0.02, 25);
    camera.position.set(1.04, 0.72, 1.12);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.24, 0.18);
    controls.minDistance = 0.28;
    controls.maxDistance = 5.2;
    controls.maxPolarAngle = Math.PI * 0.49;

    // Neutral monochrome studio lighting (no colored rims)
    const hemi = new THREE.HemisphereLight(0xffffff, 0xd4d4d4, 1.15);
    scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.55);
    key.position.set(1.6, 2.8, 1.4);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.bias = -0.0005;
    scene.add(key);

    const fill = new THREE.DirectionalLight(0xf5f5f5, 0.65);
    fill.position.set(-1.6, 1.2, -1.2);
    scene.add(fill);

    // Architectural drafting floor
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(2.6, 72),
      new THREE.MeshStandardMaterial({ color: 0xf7f7f7, roughness: 0.95, metalness: 0.0 }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const grid = new THREE.GridHelper(3.6, 36, 0xd8d8d8, 0xebebeb);
    grid.position.y = 0.001;
    scene.add(grid);

    // Robot Z-up frame converted to Three.js Y-up
    const world = new THREE.Group();
    world.rotation.x = -Math.PI / 2;
    scene.add(world);

    // Desk slab (+Y in robot frame)
    const deskMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.92, 0.58, 0.014),
      new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.85, metalness: 0.0 }),
    );
    deskMesh.position.set(0, 0.24, -0.008);
    deskMesh.receiveShadow = true;
    world.add(deskMesh);

    const deskBorder = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.92, 0.58, 0.015)),
      new THREE.LineBasicMaterial({ color: 0x222222, transparent: true, opacity: 0.35 }),
    );
    deskBorder.position.copy(deskMesh.position);
    world.add(deskBorder);

    // Range drafting arcs behind the table (-Y hemisphere)
    for (const [radius, opacity] of [
      [0.65, 0.32],
      [1.25, 0.2],
      [1.85, 0.12],
    ] as const) {
      const arcGeo = new THREE.RingGeometry(radius, radius + 0.005, 64, 1, -Math.PI * 0.92, Math.PI * 0.84);
      const arcMat = new THREE.MeshBasicMaterial({
        color: 0x111111,
        side: THREE.DoubleSide,
        transparent: true,
        opacity,
      });
      const arc = new THREE.Mesh(arcGeo, arcMat);
      arc.position.z = 0.002;
      world.add(arc);
    }

    // End-effector trail and planned trajectory
    const trailGeo = new THREE.BufferGeometry();
    const trailMat = new THREE.LineBasicMaterial({ color: 0x666666, transparent: true, opacity: 0.55 });
    const trailLine = new THREE.Line(trailGeo, trailMat);
    world.add(trailLine);
    trailLineRef.current = trailLine;

    const planGeo = new THREE.BufferGeometry();
    const planMat = new THREE.LineBasicMaterial({ color: 0x111111, transparent: true, opacity: 0.85 });
    const planLine = new THREE.Line(planGeo, planMat);
    world.add(planLine);
    planLineRef.current = planLine;

    // Live camera sightline
    const camSightGeo = new THREE.BufferGeometry();
    const camSightMat = new THREE.LineBasicMaterial({ color: 0x999999, transparent: true, opacity: 0.45 });
    const camSightLine = new THREE.Line(camSightGeo, camSightMat);
    camSightLine.visible = false;
    world.add(camSightLine);

    // Local model predicted next move vector
    const predVecGeo = new THREE.BufferGeometry();
    const predVecMat = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.9 });
    const predVecLine = new THREE.Line(predVecGeo, predVecMat);
    predVecLine.visible = false;
    world.add(predVecLine);

    const predOrbMat = new THREE.MeshBasicMaterial({ color: 0x000000 });
    const predOrb = new THREE.Mesh(new THREE.SphereGeometry(0.018, 16, 16), predOrbMat);
    predOrb.visible = false;
    world.add(predOrb);

    const predAimGeo = new THREE.BufferGeometry();
    const predAimMat = new THREE.LineBasicMaterial({ color: 0x444444, transparent: true, opacity: 0.45 });
    const predAimLine = new THREE.Line(predAimGeo, predAimMat);
    predAimLine.visible = false;
    world.add(predAimLine);

    // 3D paper cube (on table, held in jaws, or in parabolic flight)
    const paperGroup = new THREE.Group();
    paperGroup.visible = false;
    world.add(paperGroup);

    const paperMesh = new THREE.Mesh(
      new THREE.IcosahedronGeometry(0.027, 0),
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.85,
        metalness: 0.0,
        flatShading: true,
      }),
    );
    paperMesh.castShadow = true;
    paperGroup.add(paperMesh);

    const paperCrease = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.IcosahedronGeometry(0.028, 0)),
      new THREE.LineBasicMaterial({ color: 0x111111, transparent: true, opacity: 0.75 }),
    );
    paperGroup.add(paperCrease);

    const paperRing = new THREE.Mesh(
      new THREE.RingGeometry(0.04, 0.047, 32),
      new THREE.MeshBasicMaterial({ color: 0x111111, side: THREE.DoubleSide, transparent: true, opacity: 0.65 }),
    );
    paperRing.visible = false;
    world.add(paperRing);

    // 3D detected face avatar, drop line, ballistic arc, and 2-POV stereo rays
    const targetGroup = new THREE.Group();
    targetGroup.visible = false;
    world.add(targetGroup);

    const headMat = new THREE.MeshStandardMaterial({
      color: 0x1a1a1a,
      roughness: 0.42,
      metalness: 0.1,
    });
    const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.082, 28, 22), headMat);
    headMesh.castShadow = true;
    targetGroup.add(headMesh);

    const eyeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const leftEye = new THREE.Mesh(new THREE.SphereGeometry(0.012, 12, 12), eyeMat);
    leftEye.position.set(-0.027, 0.074, 0.015);
    const rightEye = new THREE.Mesh(new THREE.SphereGeometry(0.012, 12, 12), eyeMat);
    rightEye.position.set(0.027, 0.074, 0.015);
    targetGroup.add(leftEye, rightEye);

    const haloMat = new THREE.MeshBasicMaterial({
      color: 0x111111,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.55,
    });
    const haloRing = new THREE.Mesh(new THREE.RingGeometry(0.112, 0.122, 48), haloMat);
    targetGroup.add(haloRing);

    const dropGeo = new THREE.BufferGeometry();
    const dropMat = new THREE.LineBasicMaterial({ color: 0x777777, transparent: true, opacity: 0.5 });
    const dropLine = new THREE.Line(dropGeo, dropMat);
    dropLine.visible = false;
    world.add(dropLine);

    const floorMarker = new THREE.Mesh(
      new THREE.RingGeometry(0.088, 0.102, 36),
      new THREE.MeshBasicMaterial({ color: 0x111111, side: THREE.DoubleSide, transparent: true, opacity: 0.55 }),
    );
    floorMarker.visible = false;
    world.add(floorMarker);

    const ballisticGeo = new THREE.BufferGeometry();
    const ballisticMat = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.9 });
    const ballisticLine = new THREE.Line(ballisticGeo, ballisticMat);
    ballisticLine.visible = false;
    world.add(ballisticLine);

    const povMat = new THREE.MeshBasicMaterial({ color: 0x111111 });
    const pov1Dot = new THREE.Mesh(new THREE.SphereGeometry(0.015, 14, 14), povMat);
    const pov2Dot = new THREE.Mesh(new THREE.SphereGeometry(0.015, 14, 14), povMat);
    pov1Dot.visible = false;
    pov2Dot.visible = false;
    world.add(pov1Dot, pov2Dot);

    const stereoRayGeo = new THREE.BufferGeometry();
    const stereoRayMat = new THREE.LineBasicMaterial({ color: 0x555555, transparent: true, opacity: 0.5 });
    const stereoRays = new THREE.LineSegments(stereoRayGeo, stereoRayMat);
    stereoRays.visible = false;
    world.add(stereoRays);

    const smoothTargetPos = new THREE.Vector3();
    let hasSmoothTarget = false;

    // Monochrome industrial materials: bead-blasted silver links, matte charcoal servos, jet-black jaws
    const manager = new THREE.LoadingManager();
    const stl = new STLLoader(manager);
    const loader = new URDFLoader(manager);

    const matLink = new THREE.MeshStandardMaterial({ color: 0xe6e6e6, roughness: 0.42, metalness: 0.25 });
    const matServo = new THREE.MeshStandardMaterial({ color: 0x202020, roughness: 0.52, metalness: 0.18 });
    const matGripper = new THREE.MeshStandardMaterial({ color: 0x333333, roughness: 0.45, metalness: 0.2 });
    const matJaw = new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.5, metalness: 0.12 });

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
          if (snap.ee.approach) {
            const a = new THREE.Vector3(snap.ee.approach[0], snap.ee.approach[1], snap.ee.approach[2]).normalize();
            camSightGeo.setFromPoints([v, v.clone().addScaledVector(a, 1.35)]);
            camSightLine.visible = true;
          }
        }
      }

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
          const dest = hasSmoothTarget ? smoothTargetPos.clone() : new THREE.Vector3(0, -1.3, 0.35);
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
        const nxtAim = new THREE.Vector3(pm.next_aim_end[0], pm.next_aim_end[1], pm.next_aim_end[2]);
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
        haloRing.rotation.x = Math.PI * 0.5;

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

  const orientation = snapshot?.folded_rest
    ? 'Parked at rest'
    : snapshot?.facing_rear
      ? 'Facing behind table'
      : 'Facing front';

  return (
    <div className="twin-wrap" ref={hostRef}>
      <div className="twin-hud-top">
        <div className="twin-readout">
          <span className="twin-readout-primary">7-DoF kinematic twin</span>
          <span className="twin-readout-num">
            {snapshot?.mode === 'real' ? 'Hardware sync' : 'Simulation'}, {orientation}
          </span>
        </div>

        <div className="twin-readout" style={{ textAlign: 'right' }}>
          <span className="twin-readout-primary">Claw position</span>
          <span className="twin-readout-num">
            {snapshot?.ee
              ? `${(snapshot.ee.pos[0] * 100).toFixed(1)}, ${(snapshot.ee.pos[1] * 100).toFixed(1)}, ${(snapshot.ee.pos[2] * 100).toFixed(1)} cm`
              : 'Unavailable'}
          </span>
        </div>
      </div>

      {(t3d?.pos || p3d?.pos || pm) && (
        <div className="twin-live-stack">
          {t3d?.pos && (
            <div className={`twin-tag ${t3d.method === 'stereo_2pov' ? 'solid' : ''}`}>
              Target ({t3d.target_type ?? 'face'}): [{t3d.pos[0].toFixed(2)}, {t3d.pos[1].toFixed(2)},{' '}
              {t3d.pos[2].toFixed(2)}] m{t3d.depth_m != null ? `, depth ${t3d.depth_m.toFixed(2)} m` : ''}
            </div>
          )}
          {p3d?.pos && (
            <div className="twin-tag">
              Paper ({p3d.state.replace('_', ' ')}): {(p3d.pos[0] * 100).toFixed(0)}, {(p3d.pos[1] * 100).toFixed(0)} cm
            </div>
          )}
          {pm && (
            <div className="twin-tag">
              Next move: {pm.action} ({pm.pan_delta_deg >= 0 ? `+${pm.pan_delta_deg}` : pm.pan_delta_deg}°,{' '}
              {pm.tilt_delta_deg >= 0 ? `+${pm.tilt_delta_deg}` : pm.tilt_delta_deg}°), {pm.latency_ms} ms
            </div>
          )}
        </div>
      )}

      <div className="twin-hud-bottom">
        <div className="twin-readout">
          <span className="twin-readout-num">
            Pan {snapshot ? `${snapshot.pan_deg >= 0 ? '+' : ''}${snapshot.pan_deg.toFixed(1)}°` : '--'}, Tilt{' '}
            {snapshot ? `${snapshot.tilt_deg >= 0 ? '+' : ''}${snapshot.tilt_deg.toFixed(1)}°` : '--'}
          </span>
        </div>

        {loadedPct < 100 && !loadErr && <div className="twin-tag">Loading meshes {loadedPct}%</div>}
        {loadErr && <div className="twin-tag solid">{loadErr}</div>}
      </div>
    </div>
  );
}
