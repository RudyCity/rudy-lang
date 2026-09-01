import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { HardDrive, Upload, File, FileText, Image, RefreshCw, Trash2, Download, CheckCircle, Database } from 'lucide-react';

export default function StorageManager() {
  const [files, setFiles] = useState([]);
  const [loading, setLoading] = useState(true);
  const [uploadSuccess, setUploadSuccess] = useState(false);

  const loadFiles = async () => {
    setLoading(true);
    try {
      const res = await api.getStorageFiles();
      setFiles(res.files || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadFiles();
  }, []);

  const handleSimulateUpload = () => {
    const newFile = {
      id: `f_${Date.now()}`,
      name: `asset_upload_${files.length + 1}.bin`,
      size_kb: +(Math.random() * 500 + 50).toFixed(1),
      mime: 'application/octet-stream',
      uploaded_at: new Date().toISOString().replace('T', ' ').substring(0, 19),
    };
    setFiles((prev) => [newFile, ...prev]);
    setUploadSuccess(true);
    setTimeout(() => setUploadSuccess(false), 3000);
  };

  const handleDelete = (id) => {
    setFiles((prev) => prev.filter((f) => f.id !== id));
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 bg-slate-900/60 border border-slate-800 p-6 rounded-2xl backdrop-blur-md">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-teal-500/10 border border-teal-500/20 text-teal-400">
            <HardDrive className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Blob &amp; Media Storage Manager</h2>
            <p className="text-xs text-slate-400 mt-0.5">S3-Compatible Object Store &amp; Local Disk Blob Assets with C-Native Streaming</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={handleSimulateUpload}
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-xs shadow-lg shadow-teal-500/20 transition-all cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload File</span>
          </button>

          <button
            onClick={loadFiles}
            className="p-2 rounded-xl bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition-all cursor-pointer border border-slate-700/50"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {uploadSuccess && (
        <div className="p-3 bg-teal-500/10 border border-teal-500/30 rounded-xl text-teal-300 text-xs flex items-center gap-2 font-mono">
          <CheckCircle className="w-4 h-4 text-teal-400" />
          <span>File successfully uploaded and stored in Rudy Blob Store!</span>
        </div>
      )}

      {/* Files Grid */}
      <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-slate-950 text-slate-400 border-b border-slate-800 uppercase tracking-wider">
              <tr>
                <th className="px-5 py-3">File Name</th>
                <th className="px-5 py-3">MIME Type</th>
                <th className="px-5 py-3">Size</th>
                <th className="px-5 py-3">Uploaded At</th>
                <th className="px-5 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {files.map((file) => (
                <tr key={file.id} className="hover:bg-slate-800/40 transition-colors">
                  <td className="px-5 py-3.5 text-white font-semibold flex items-center gap-2">
                    {file.mime.includes('image') ? (
                      <Image className="w-4 h-4 text-cyan-400" />
                    ) : file.mime.includes('sql') ? (
                      <Database className="w-4 h-4 text-amber-400" />
                    ) : (
                      <File className="w-4 h-4 text-teal-400" />
                    )}
                    <span>{file.name}</span>
                  </td>
                  <td className="px-5 py-3.5 text-slate-400">{file.mime}</td>
                  <td className="px-5 py-3.5 text-cyan-400 font-bold">{file.size_kb} KB</td>
                  <td className="px-5 py-3.5 text-slate-400">{file.uploaded_at}</td>
                  <td className="px-5 py-3.5 text-right">
                    <button
                      onClick={() => handleDelete(file.id)}
                      className="p-1.5 rounded-lg text-red-400 hover:bg-red-500/10 transition-colors cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
